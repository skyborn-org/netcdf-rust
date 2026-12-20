//! PyO3 bridge for pure-Rust `netcdf-reader::cf` axis, bounds, CRS, and time decoding.

use std::sync::Arc;

use netcdf_reader::cf::{
    decode_times_exact, parse_time_units, CfAxisType, CfCalendar, CfCrs, CfDateTime,
    CfTimeCoordinate, CfTimeRef, CfTimeUnit,
};
use netcdf_reader::NcFile;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::nc_err_to_py;

pub(crate) type CfDateTuple = (i32, u8, u8, u8, u8, u8, u32);

fn axis_type_str(axis: CfAxisType) -> &'static str {
    match axis {
        CfAxisType::T => "T",
        CfAxisType::X => "X",
        CfAxisType::Y => "Y",
        CfAxisType::Z => "Z",
        CfAxisType::Unknown => "unknown",
    }
}

fn time_unit_str(unit: CfTimeUnit) -> &'static str {
    match unit {
        CfTimeUnit::Nanoseconds => "nanoseconds",
        CfTimeUnit::Microseconds => "microseconds",
        CfTimeUnit::Milliseconds => "milliseconds",
        CfTimeUnit::Seconds => "seconds",
        CfTimeUnit::Minutes => "minutes",
        CfTimeUnit::Hours => "hours",
        CfTimeUnit::Days => "days",
        CfTimeUnit::Weeks => "weeks",
        CfTimeUnit::Months => "months",
        CfTimeUnit::Years => "years",
        CfTimeUnit::CalendarMonths => "calendar_months",
        CfTimeUnit::CalendarYears => "calendar_years",
        CfTimeUnit::CommonYears => "common_years",
        CfTimeUnit::LeapYears => "leap_years",
    }
}

pub(crate) fn calendar_str(calendar: CfCalendar) -> &'static str {
    match calendar {
        CfCalendar::Standard => "standard",
        CfCalendar::ProlepticGregorian => "proleptic_gregorian",
        CfCalendar::NoLeap => "noleap",
        CfCalendar::AllLeap => "all_leap",
        CfCalendar::Day360 => "360_day",
        CfCalendar::Julian => "julian",
        CfCalendar::None => "none",
    }
}

fn datetime_to_tuple(dt: CfDateTime) -> CfDateTuple {
    (
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        dt.second,
        dt.nanosecond,
    )
}

fn time_ref_to_dict<'py>(py: Python<'py>, time_ref: &CfTimeRef) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("unit", time_unit_str(time_ref.unit))?;
    d.set_item("calendar", calendar_str(time_ref.calendar))?;
    d.set_item("epoch", datetime_to_tuple(time_ref.epoch))?;
    d.set_item("epoch_iso", time_ref.epoch.to_string())?;
    Ok(d)
}

pub(crate) fn time_coord_to_dict<'py>(
    py: Python<'py>,
    coord: &CfTimeCoordinate<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = time_ref_to_dict(py, &coord.time_ref)?;
    d.set_item("name", &coord.variable.name)?;
    d.set_item("dimension", &coord.dimension.name)?;
    d.set_item("size", coord.dimension.size)?;
    Ok(d)
}

fn crs_to_dict<'py>(py: Python<'py>, crs: &CfCrs) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("grid_mapping_name", &crs.grid_mapping_name)?;
    d.set_item("semi_major_axis", crs.semi_major_axis)?;
    d.set_item("semi_minor_axis", crs.semi_minor_axis)?;
    d.set_item("earth_radius", crs.earth_radius)?;
    d.set_item("inverse_flattening", crs.inverse_flattening)?;
    d.set_item("prime_meridian_name", &crs.prime_meridian_name)?;
    d.set_item("reference_ellipsoid_name", &crs.reference_ellipsoid_name)?;
    d.set_item("horizontal_datum_name", &crs.horizontal_datum_name)?;
    d.set_item(
        "latitude_of_projection_origin",
        crs.latitude_of_projection_origin,
    )?;
    d.set_item(
        "longitude_of_central_meridian",
        crs.longitude_of_central_meridian,
    )?;
    d.set_item(
        "scale_factor_at_projection_origin",
        crs.scale_factor_at_projection_origin,
    )?;
    d.set_item("false_easting", crs.false_easting)?;
    d.set_item("false_northing", crs.false_northing)?;
    d.set_item("standard_parallel", &crs.standard_parallel)?;
    d.set_item(
        "longitude_of_projection_origin",
        crs.longitude_of_projection_origin,
    )?;
    d.set_item(
        "straight_vertical_longitude_from_pole",
        crs.straight_vertical_longitude_from_pole,
    )?;
    d.set_item("grid_north_pole_longitude", crs.grid_north_pole_longitude)?;
    d.set_item("north_pole_grid_longitude", crs.north_pole_grid_longitude)?;
    d.set_item("grid_north_pole_latitude", crs.grid_north_pole_latitude)?;
    d.set_item("epsg", crs.epsg)?;
    Ok(d)
}

fn axes_to_py_list<'py>(
    py: Python<'py>,
    axes: &[netcdf_reader::cf::CfCoordinateAxis<'_>],
) -> PyResult<Py<PyList>> {
    let items: Vec<(String, String, &'static str)> = axes
        .iter()
        .map(|a| {
            (
                a.variable.name.clone(),
                a.dimension.name.clone(),
                axis_type_str(a.axis_type),
            )
        })
        .collect();
    Ok(PyList::new(py, items)?.unbind())
}

pub(crate) fn normalize_group_arg(group_path: Option<&str>) -> &str {
    let trimmed = group_path.unwrap_or("").trim_matches('/');
    if trimmed.is_empty() {
        "/"
    } else {
        trimmed
    }
}

pub(crate) fn coordinate_axes<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: Option<&str>,
) -> PyResult<Py<PyList>> {
    let axes = file
        .cf_coordinate_axes(normalize_group_arg(group_path))
        .map_err(nc_err_to_py)?;
    axes_to_py_list(py, &axes)
}

pub(crate) fn variable_axes<'py>(
    py: Python<'py>,
    file: &NcFile,
    full_path: &str,
) -> PyResult<Py<PyList>> {
    let axes = file.cf_variable_axes(full_path).map_err(nc_err_to_py)?;
    axes_to_py_list(py, &axes)
}

pub(crate) fn variable_bounds(file: &NcFile, full_path: &str) -> PyResult<Option<String>> {
    let found = file.cf_variable_bounds(full_path).map_err(nc_err_to_py)?;
    Ok(found.map(|v| v.name.clone()))
}

pub(crate) fn variable_crs<'py>(
    py: Python<'py>,
    file: &NcFile,
    full_path: &str,
) -> PyResult<Option<Py<PyDict>>> {
    let found = file.cf_variable_crs(full_path).map_err(nc_err_to_py)?;
    match found {
        Some(crs) => Ok(Some(crs_to_dict(py, &crs)?.unbind())),
        None => Ok(None),
    }
}

pub(crate) fn time_coordinates<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: Option<&str>,
) -> PyResult<Py<PyList>> {
    let coords = file
        .cf_time_coordinates(normalize_group_arg(group_path))
        .map_err(nc_err_to_py)?;
    let items: Vec<Bound<'py, PyDict>> = coords
        .iter()
        .map(|c| time_coord_to_dict(py, c))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.unbind())
}

pub(crate) fn time_coordinates_with_errors<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: Option<&str>,
) -> PyResult<Py<PyTuple>> {
    let (coords, errs) = file
        .cf_time_coordinates_with_errors(normalize_group_arg(group_path))
        .map_err(nc_err_to_py)?;
    let ok_items: Vec<Bound<'py, PyDict>> = coords
        .iter()
        .map(|c| time_coord_to_dict(py, c))
        .collect::<PyResult<_>>()?;
    let err_items: Vec<(String, String)> = errs
        .into_iter()
        .map(|(name, err)| (name, err.to_string()))
        .collect();
    Ok(PyTuple::new(
        py,
        [
            PyList::new(py, ok_items)?.into_any(),
            PyList::new(py, err_items)?.into_any(),
        ],
    )?
    .unbind())
}

pub(crate) fn variable_time_coordinate<'py>(
    py: Python<'py>,
    file: &NcFile,
    full_path: &str,
) -> PyResult<Option<Py<PyDict>>> {
    let found = file
        .cf_variable_time_coordinate(full_path)
        .map_err(nc_err_to_py)?;
    match found {
        Some(coord) => Ok(Some(time_coord_to_dict(py, &coord)?.unbind())),
        None => Ok(None),
    }
}

pub(crate) fn decode_time_variable<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    threads: Option<usize>,
) -> PyResult<Py<PyTuple>> {
    let var = file.variable(&full_path).map_err(nc_err_to_py)?;
    let time_ref = netcdf_reader::cf::time_ref_from_variable(var)
        .map_err(nc_err_to_py)?
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "variable '{full_path}' does not carry CF time 'units'"
            ))
        })?;
    let file_cloned = Arc::clone(file);
    let path_owned = full_path;
    let time_ref_cloned = time_ref.clone();
    let decoded = py
        .detach(move || {
            netcdf_planner::run_with_threads(threads, move || -> netcdf_reader::Result<_> {
                let raw = file_cloned.read_variable_as_f64(&path_owned)?;
                let vals: Vec<f64> = raw.iter().copied().collect();
                let dts = decode_times_exact(&vals, &time_ref_cloned)?;
                Ok(dts.into_iter().map(datetime_to_tuple).collect::<Vec<_>>())
            })
        })
        .map_err(nc_err_to_py)?;
    let meta = time_ref_to_dict(py, &time_ref)?;
    Ok(PyTuple::new(py, [meta.into_any(), PyList::new(py, decoded)?.into_any()])?.unbind())
}

/// Decode numeric CF time offsets using pure-Rust calendar arithmetic.
///
/// Returns a list of ``(year, month, day, hour, minute, second, nanosecond)`` tuples.
#[pyfunction]
#[pyo3(signature = (values, units, calendar="standard"))]
fn decode_cf_times(
    py: Python<'_>,
    values: Vec<f64>,
    units: &str,
    calendar: &str,
) -> PyResult<Vec<CfDateTuple>> {
    let cal = CfCalendar::parse(calendar).map_err(nc_err_to_py)?;
    let time_ref = parse_time_units(units, cal).map_err(nc_err_to_py)?;
    let decoded = py
        .detach(move || decode_times_exact(&values, &time_ref))
        .map_err(nc_err_to_py)?;
    Ok(decoded.into_iter().map(datetime_to_tuple).collect())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_cf_times, m)?)?;
    Ok(())
}
