//! Machine-readable backend metadata and capability flags for runtime inspection.

use netcdf_ops::supported_filters as rs_supported_filters;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::arrow_ffi::arrow_abi_version;
use crate::dlpack::{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};

/// Return structured backend metadata describing build configuration and codecs.
#[pyfunction]
fn backend_info<'py>(py: Python<'py>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", "netcdf-rust")?;
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("rust_edition", "2021")?;
    d.set_item("gil_free", true)?;
    d.set_item(
        "dlpack_abi_version",
        PyTuple::new(py, [DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION])?,
    )?;
    d.set_item("arrow_c_data_interface", true)?;
    let (arrow_maj, arrow_min) = arrow_abi_version();
    d.set_item(
        "arrow_abi_version",
        PyTuple::new(py, [arrow_maj, arrow_min])?,
    )?;

    let formats = PyList::new(
        py,
        [
            "CLASSIC",
            "OFFSET64",
            "CDF5",
            "NETCDF4",
            "NETCDF4_CLASSIC",
            "HDF4",
        ],
    )?;
    d.set_item("supported_formats", formats)?;

    let features = PyList::new(py, ["netcdf4", "rayon", "cf", "remote", "cdl", "ops"])?;
    d.set_item("features", features)?;

    let default_threads = netcdf_planner::effective_parallelism();
    d.set_item("default_threads", default_threads)?;

    let filters = PyList::empty(py);
    for cap in rs_supported_filters() {
        let fd = PyDict::new(py);
        fd.set_item("id", cap.id)?;
        fd.set_item("name", cap.name)?;
        fd.set_item("can_read", cap.can_read)?;
        fd.set_item("can_write", cap.can_write)?;
        filters.append(fd)?;
    }
    d.set_item("filters", filters)?;
    Ok(d.unbind())
}

/// Return machine-readable boolean capability flags for feature negotiation.
#[pyfunction]
fn capabilities<'py>(py: Python<'py>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("read_classic", true)?;
    d.set_item("read_cdf5", true)?;
    d.set_item("read_netcdf4", true)?;
    d.set_item("read_hdf4", true)?;
    d.set_item("write_classic", true)?;
    d.set_item("write_cdf5", true)?;
    d.set_item("write_netcdf4", true)?;
    d.set_item("parallel_read", true)?;
    d.set_item("remote_range_read", true)?;
    d.set_item("cf_lint", true)?;
    d.set_item("cf_dsg", true)?;
    d.set_item("cf_geometries", true)?;
    d.set_item("cdl_dump", true)?;
    d.set_item("cdl_compile", true)?;
    d.set_item("dlpack", true)?;
    d.set_item("arrow_c_data_interface", true)?;
    d.set_item("chunk_manifest_classic", true)?;
    d.set_item("chunk_manifest_hdf5", true)?;
    d.set_item("coalesced_batch_read", true)?;
    d.set_item("multi_file_datatree", true)?;
    d.set_item("dask_hlg_layer", true)?;
    d.set_item("dataframe_bridge", true)?;
    d.set_item("virtualizarr_plugin", true)?;
    d.set_item("storage_medium_detection", true)?;
    d.set_item("single_file_decoupled_io", true)?;
    d.set_item("offline_storage_policy", true)?;
    Ok(d.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    Ok(())
}
