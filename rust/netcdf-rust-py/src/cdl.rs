//! PyO3 bindings for pure-Rust `netcdf-cdl` (`dump_cdl` and `compile_cdl`).

use std::fs::File;
use std::io::{BufWriter, Write};

use netcdf_cdl::{
    compile_cdl_to_bytes, compile_cdl_to_file, compile_cdl_to_file_exclusive,
    dump_file_to_path_with_options, dump_file_to_string_with_options, dump_nc_file, dump_to_string,
    format_kind_name, parse_format_kind, CdlError, DumpFormat, DumpOptions, IndexStyle,
};
use netcdf_reader::NcFile;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::exceptions::io_err_to_py;
use crate::ffi_detach::detach_scoped;

fn cdl_err_to_py(err: CdlError) -> PyErr {
    match &err {
        CdlError::Io(io_err) => io_err_to_py(io_err, err.to_string()),
        CdlError::Syntax { .. } | CdlError::Semantic { .. } | CdlError::InvalidOption(_) => {
            PyValueError::new_err(err.to_string())
        }
        CdlError::Reader(nc_err) => {
            let msg = err.to_string();
            crate::exceptions::resource_limit_override(nc_err, &msg)
                .unwrap_or_else(|| PyRuntimeError::new_err(msg))
        }
        CdlError::Core(_) | CdlError::Writer(_) => PyRuntimeError::new_err(err.to_string()),
    }
}

fn parse_dump_format(raw: &str) -> PyResult<DumpFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cdl" => Ok(DumpFormat::Cdl),
        "ncml" | "xml" => Ok(DumpFormat::Ncml),
        "json" => Ok(DumpFormat::Json),
        "kind" | "format" => Ok(DumpFormat::FormatKind),
        other => Err(PyValueError::new_err(format!(
            "unsupported dump output_format '{other}'; expected 'cdl', 'ncml', 'json', or 'kind'"
        ))),
    }
}

fn parse_index_style(raw: Option<&str>, flag: &str) -> PyResult<IndexStyle> {
    match raw {
        None => Ok(IndexStyle::None),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Ok(IndexStyle::None),
            "c" => Ok(IndexStyle::C),
            "fortran" | "f" => Ok(IndexStyle::Fortran),
            other => Err(PyValueError::new_err(format!(
                "invalid {flag} index style '{other}'; expected 'c' or 'fortran'"
            ))),
        },
    }
}

pub(crate) fn dump_nc_file_py(
    py: Python<'_>,
    file: std::sync::Arc<NcFile>,
    output_format: &str,
    header_only: bool,
    coord_data_only: bool,
    dataset_name: Option<&str>,
    location: Option<&str>,
    output_path: Option<&str>,
) -> PyResult<Option<String>> {
    let options = DumpOptions {
        format: parse_dump_format(output_format)?,
        header_only,
        coord_data_only,
        special_attrs: false,
        iso_times: false,
        variables: None,
        groups: None,
        precision: None,
        line_length: 80,
        brief_annotation: IndexStyle::None,
        full_annotation: IndexStyle::None,
        dataset_name: dataset_name.map(str::to_string),
        location: location.map(str::to_string),
    };
    if let Some(out) = output_path {
        let out_owned = out.to_string();
        detach_scoped(py, None, move || {
            let mut writer = BufWriter::new(File::create(&out_owned)?);
            dump_nc_file(&file, &options, &mut writer)?;
            writer.flush()?;
            Ok::<_, CdlError>(())
        })
        .map_err(cdl_err_to_py)?;
        Ok(None)
    } else {
        let text = detach_scoped(py, None, move || dump_to_string(&file, &options))
            .map_err(cdl_err_to_py)?;
        Ok(Some(text))
    }
}

#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    output_format="cdl",
    header_only=false,
    coord_data_only=false,
    special_attrs=false,
    iso_times=false,
    variables=None,
    groups=None,
    precision=None,
    line_length=80,
    brief_annotation=None,
    full_annotation=None,
    output_path=None,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors ncdump CLI flags directly in Python API"
)]
fn dump_cdl(
    py: Python<'_>,
    path: &str,
    output_format: &str,
    header_only: bool,
    coord_data_only: bool,
    special_attrs: bool,
    iso_times: bool,
    variables: Option<Vec<String>>,
    groups: Option<Vec<String>>,
    precision: Option<(usize, usize)>,
    line_length: usize,
    brief_annotation: Option<&str>,
    full_annotation: Option<&str>,
    output_path: Option<&str>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<String>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let open_opts = crate::security::open_options_from_security(parsed_security);
    let options = DumpOptions {
        format: parse_dump_format(output_format)?,
        header_only,
        coord_data_only,
        special_attrs,
        iso_times,
        variables,
        groups,
        precision,
        line_length,
        brief_annotation: parse_index_style(brief_annotation, "brief_annotation")?,
        full_annotation: parse_index_style(full_annotation, "full_annotation")?,
        dataset_name: None,
        location: None,
    };
    let path_owned = path.to_string();
    if let Some(out) = output_path {
        let out_owned = out.to_string();
        detach_scoped(py, None, move || {
            dump_file_to_path_with_options(&path_owned, &out_owned, &options, open_opts)
        })
        .map_err(cdl_err_to_py)?;
        Ok(None)
    } else {
        let text = detach_scoped(py, None, move || {
            dump_file_to_string_with_options(&path_owned, &options, open_opts)
        })
        .map_err(cdl_err_to_py)?;
        Ok(Some(text))
    }
}

#[pyfunction]
#[pyo3(signature = (cdl, output_path=None, *, format=None, exclusive=false))]
fn compile_cdl<'py>(
    py: Python<'py>,
    cdl: &str,
    output_path: Option<&str>,
    format: Option<&str>,
    exclusive: bool,
) -> PyResult<Py<PyAny>> {
    let fmt = format
        .map(parse_format_kind)
        .transpose()
        .map_err(cdl_err_to_py)?;
    let cdl_owned = cdl.to_string();
    if let Some(out) = output_path {
        let out_owned = out.to_string();
        let written = detach_scoped(py, None, move || {
            if exclusive {
                compile_cdl_to_file_exclusive(&cdl_owned, &out_owned, fmt)
            } else {
                compile_cdl_to_file(&cdl_owned, &out_owned, fmt)
            }
        })
        .map_err(cdl_err_to_py)?;
        Ok(format_kind_name(written)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    } else {
        let (_written, bytes) =
            detach_scoped(py, None, move || compile_cdl_to_bytes(&cdl_owned, fmt))
                .map_err(cdl_err_to_py)?;
        Ok(PyBytes::new(py, &bytes).into_any().unbind())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dump_cdl, m)?)?;
    m.add_function(wrap_pyfunction!(compile_cdl, m)?)?;
    Ok(())
}
