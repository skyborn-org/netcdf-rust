//! PyO3 bridge for pure-Rust `netcdf-reader::cf` axis, bounds, CRS, and time decoding.

use std::sync::Arc;

use crate::ffi_detach::detach_scoped;

use netcdf_core::NcType;
use netcdf_reader::cf::{
    decode_datetimes_to_epoch, decode_day_as_format_i128_to_epoch, decode_day_as_format_to_epoch,
    decode_day_as_formats, decode_day_as_formats_i128, decode_timedeltas_i128_to_epoch,
    decode_timedeltas_to_epoch, decode_times_exact, decode_times_i128_exact,
    decode_times_i128_to_epoch, decode_times_to_epoch, parse_time_kind, parse_time_units,
    CfAxisType, CfCalendar, CfCrs, CfDateTime, CfTimeCoordinate, CfTimeKind, CfTimeRef, CfTimeUnit,
    CfTimeVariable, EpochDecodeOutcome, EpochFallback, EpochTimeUnitRequest,
};
use netcdf_reader::NcFile;
use numpy::{PyArray1, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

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

fn parse_duration_unit(units: &str, calendar: CfCalendar) -> PyResult<CfTimeUnit> {
    match parse_time_kind(units, calendar).map_err(nc_err_to_py)? {
        Some(CfTimeKind::Duration(unit)) => Ok(unit),
        Some(CfTimeKind::Since(_)) => Err(PyValueError::new_err(format!(
            "expected duration units without 'since', got '{units}'"
        ))),
        Some(CfTimeKind::DayAsFormat) => Err(PyValueError::new_err(format!(
            "expected duration units, got CDO day-as-format '{units}'"
        ))),
        None => Err(PyValueError::new_err(format!(
            "unsupported duration time units '{units}'"
        ))),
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

fn time_kind_to_dict<'py>(py: Python<'py>, kind: &CfTimeKind) -> PyResult<Bound<'py, PyDict>> {
    match kind {
        CfTimeKind::Since(time_ref) => {
            let d = time_ref_to_dict(py, time_ref)?;
            d.set_item("kind", "since")?;
            Ok(d)
        }
        CfTimeKind::Duration(unit) => {
            let d = PyDict::new(py);
            d.set_item("kind", "duration")?;
            d.set_item("unit", time_unit_str(*unit))?;
            Ok(d)
        }
        CfTimeKind::DayAsFormat => {
            let d = PyDict::new(py);
            d.set_item("kind", "day_as_format")?;
            Ok(d)
        }
    }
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

enum TimeInput<'py> {
    F64Slice(PyReadonlyArrayDyn<'py, f64>, Vec<usize>),
    F64Vec(Vec<f64>, Vec<usize>),
    IntVec(Vec<i128>, Vec<usize>),
}

impl TimeInput<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::F64Slice(_, s) | Self::F64Vec(_, s) | Self::IntVec(_, s) => s,
        }
    }

    fn dispatch<R>(
        &self,
        on_f64: impl FnOnce(&[f64]) -> R,
        on_int: impl FnOnce(&[i128]) -> R,
    ) -> R {
        match self {
            Self::F64Slice(arr, _) => match arr.as_slice() {
                Ok(slice) => on_f64(slice),
                Err(_) => {
                    let owned: Vec<f64> = arr.as_array().iter().copied().collect();
                    on_f64(&owned)
                }
            },
            Self::F64Vec(vec, _) => on_f64(vec),
            Self::IntVec(vec, _) => on_int(vec),
        }
    }
}

enum OwnedTimeInput {
    Float(Vec<f64>, Vec<usize>),
    Int(Vec<i128>, Vec<usize>),
}

impl OwnedTimeInput {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Float(_, s) | Self::Int(_, s) => s,
        }
    }

    fn dispatch<R>(
        &self,
        on_f64: impl FnOnce(&[f64]) -> R,
        on_int: impl FnOnce(&[i128]) -> R,
    ) -> R {
        match self {
            Self::Float(vec, _) => on_f64(vec),
            Self::Int(vec, _) => on_int(vec),
        }
    }
}

fn extract_native_time_array<'py>(values: &Bound<'py, PyAny>) -> Option<TimeInput<'py>> {
    if let Ok(arr) = values.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let shape = arr.as_array().shape().to_vec();
        return Some(TimeInput::F64Slice(arr, shape));
    }
    if let Ok(arr) = values.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        let view = arr.as_array();
        let shape = view.shape().to_vec();
        return Some(TimeInput::F64Vec(
            view.iter().map(|&v| f64::from(v)).collect(),
            shape,
        ));
    }
    macro_rules! try_extract_int_arr {
        ($($ty:ty),+ $(,)?) => {
            $(
                if let Ok(arr) = values.extract::<PyReadonlyArrayDyn<'py, $ty>>() {
                    let view = arr.as_array();
                    let shape = view.shape().to_vec();
                    return Some(TimeInput::IntVec(
                        view.iter().map(|&v| i128::from(v)).collect(),
                        shape,
                    ));
                }
            )+
        };
    }
    try_extract_int_arr!(i64, u64, i32, u32, i16, u16, i8, u8);
    None
}

fn owned_time_input(input: TimeInput<'_>) -> TimeInput<'static> {
    match input {
        TimeInput::F64Slice(arr, shape) => {
            let owned: Vec<f64> = arr.as_array().iter().copied().collect();
            TimeInput::F64Vec(owned, shape)
        }
        TimeInput::F64Vec(vec, shape) => TimeInput::F64Vec(vec, shape),
        TimeInput::IntVec(vec, shape) => TimeInput::IntVec(vec, shape),
    }
}

fn extract_time_input_inner<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    allow_asarray: bool,
) -> PyResult<TimeInput<'py>> {
    if let Some(native) = extract_native_time_array(values) {
        return Ok(native);
    }
    if values.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(
            "boolean values are not valid CF time offsets",
        ));
    }
    if let Ok(untyped) = values.cast::<PyUntypedArray>() {
        let descr = untyped.dtype();
        let kind: char = descr.getattr("kind")?.extract()?;
        let itemsize: usize = descr.getattr("itemsize")?.extract()?;
        if kind == 'b' {
            return Err(PyValueError::new_err(
                "boolean values are not valid CF time offsets",
            ));
        }
        let target_dtype = match (kind, itemsize) {
            ('i', 1..=8) => Some("=i8"),
            ('u', 1..=8) => Some("=u8"),
            ('f', 2 | 4 | 8) => Some("=f8"),
            _ => None,
        };
        if let Some(dt) = target_dtype {
            let np = py.import("numpy")?;
            let native_arr = np.call_method1("asarray", (values, dt))?;
            if let Some(parsed) = extract_native_time_array(&native_arr) {
                return Ok(owned_time_input(parsed));
            }
        }
    }
    if let Ok(v) = values.extract::<i128>() {
        return Ok(TimeInput::IntVec(vec![v], Vec::new()));
    }
    if let Ok(v) = values.extract::<f64>() {
        return Ok(TimeInput::F64Vec(vec![v], Vec::new()));
    }
    if let Ok(ints) = values.extract::<Vec<i128>>() {
        let len = ints.len();
        return Ok(TimeInput::IntVec(ints, vec![len]));
    }
    if let Ok(floats) = values.extract::<Vec<f64>>() {
        let len = floats.len();
        return Ok(TimeInput::F64Vec(floats, vec![len]));
    }
    if allow_asarray {
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (values,))?;
        return Ok(owned_time_input(extract_time_input_inner(
            py, &arr_obj, false,
        )?));
    }
    Err(PyValueError::new_err(format!(
        "unsupported CF time values: {values}"
    )))
}

fn extract_time_input<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
) -> PyResult<TimeInput<'py>> {
    extract_time_input_inner(py, values, true)
}

fn pack_i64_to_numpy_temporal<'py>(
    py: Python<'py>,
    values: Vec<i64>,
    dtype_prefix: &str,
    unit: &str,
    shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let raw = PyArray1::from_vec(py, values);
    let dtype_spec = format!("{dtype_prefix}[{unit}]");
    let viewed = raw.call_method1("view", (dtype_spec,))?;
    if shape.len() == 1 {
        return Ok(viewed.unbind());
    }
    let shape_tuple = PyTuple::new(py, shape)?;
    Ok(viewed.call_method1("reshape", (shape_tuple,))?.unbind())
}

fn build_nested_tuples<'py>(
    py: Python<'py>,
    dts: &[CfDateTime],
    shape: &[usize],
) -> PyResult<Py<PyAny>> {
    if shape.is_empty() {
        if dts.len() != 1 {
            return Err(PyValueError::new_err(format!(
                "expected 1 element for 0-D CF time output, got {}",
                dts.len()
            )));
        }
        return Ok(datetime_to_tuple(dts[0])
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    if shape.len() == 1 {
        let items: Vec<CfDateTuple> = dts.iter().copied().map(datetime_to_tuple).collect();
        return Ok(PyList::new(py, items)?.into_any().unbind());
    }
    let outer = shape[0];
    let rest = &shape[1..];
    let stride = rest
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("CF time output shape overflows usize"))?;
    let list = PyList::empty(py);
    for i in 0..outer {
        let start = i * stride;
        let end = start + stride;
        if end > dts.len() {
            return Err(PyValueError::new_err(
                "decoded CF time count does not match variable shape",
            ));
        }
        list.append(build_nested_tuples(py, &dts[start..end], rest)?)?;
    }
    Ok(list.into_any().unbind())
}

fn diag_ok<'py>(py: Python<'py>, unit: &str, calendar: CfCalendar) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ok", true)?;
    d.set_item("unit", unit)?;
    d.set_item("calendar", calendar_str(calendar))?;
    d.set_item("fallback_reason", py.None())?;
    d.set_item("index", py.None())?;
    d.set_item("detail", py.None())?;
    Ok(d)
}

fn diag_fallback<'py>(py: Python<'py>, fb: &EpochFallback) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ok", false)?;
    d.set_item("unit", fb.requested_unit)?;
    d.set_item("calendar", calendar_str(fb.calendar))?;
    d.set_item("fallback_reason", fb.reason.as_str())?;
    d.set_item("index", fb.index)?;
    d.set_item("detail", &fb.detail)?;
    Ok(d)
}

fn outcome_to_py_pair<'py>(
    py: Python<'py>,
    outcome: EpochDecodeOutcome,
    dtype_prefix: &str,
    calendar: CfCalendar,
    shape: &[usize],
) -> PyResult<Py<PyTuple>> {
    match outcome {
        EpochDecodeOutcome::Packed { unit, values } => {
            let arr = pack_i64_to_numpy_temporal(py, values, dtype_prefix, unit.as_str(), shape)?;
            let diag = diag_ok(py, unit.as_str(), calendar)?;
            Ok(PyTuple::new(py, [arr.into_bound(py), diag.into_any()])?.unbind())
        }
        EpochDecodeOutcome::Fallback(fb) => {
            let diag = diag_fallback(py, &fb)?;
            Ok(PyTuple::new(py, [py.None().into_bound(py), diag.into_any()])?.unbind())
        }
    }
}

fn outcome_to_py_array<'py>(
    py: Python<'py>,
    outcome: EpochDecodeOutcome,
    dtype_prefix: &str,
    shape: &[usize],
) -> PyResult<Py<PyAny>> {
    match outcome {
        EpochDecodeOutcome::Packed { unit, values } => {
            pack_i64_to_numpy_temporal(py, values, dtype_prefix, unit.as_str(), shape)
        }
        EpochDecodeOutcome::Fallback(fb) => Err(PyValueError::new_err(format!(
            "{}: {}",
            fb.reason.as_str(),
            fb.detail
        ))),
    }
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

pub(crate) fn time_variables<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: Option<&str>,
) -> PyResult<Py<PyTuple>> {
    let (vars, errs) = file
        .cf_time_variables(normalize_group_arg(group_path))
        .map_err(nc_err_to_py)?;
    let ok_items = PyList::empty(py);
    for entry in vars {
        let d = match entry {
            CfTimeVariable::Numeric {
                variable,
                dimension,
                kind,
            } => {
                let meta = time_kind_to_dict(py, &kind)?;
                meta.set_item("name", &variable.name)?;
                meta.set_item("dimension", dimension.map(|dim| dim.name.as_str()))?;
                meta.set_item("storage", "numeric")?;
                meta
            }
            CfTimeVariable::Char {
                variable,
                dimension,
            } => {
                let meta = PyDict::new(py);
                meta.set_item("kind", "char")?;
                meta.set_item("name", &variable.name)?;
                meta.set_item("dimension", &dimension.name)?;
                meta.set_item("storage", "char")?;
                meta
            }
        };
        ok_items.append(d)?;
    }
    let err_items: Vec<(String, String)> = errs
        .into_iter()
        .map(|(name, err)| (name, err.to_string()))
        .collect();
    Ok(PyTuple::new(
        py,
        [ok_items.into_any(), PyList::new(py, err_items)?.into_any()],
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

fn read_variable_time_input(
    py: Python<'_>,
    file: &Arc<NcFile>,
    full_path: String,
    dtype: NcType,
    shape: Vec<usize>,
    threads: Option<usize>,
) -> PyResult<OwnedTimeInput> {
    let file_cloned = Arc::clone(file);
    detach_scoped(py, threads, move || -> netcdf_reader::Result<_> {
        match dtype {
            NcType::Int64 => {
                let raw = file_cloned.read_variable::<i64>(&full_path)?;
                Ok(OwnedTimeInput::Int(
                    raw.into_iter().map(i128::from).collect(),
                    shape,
                ))
            }
            NcType::UInt64 => {
                let raw = file_cloned.read_variable::<u64>(&full_path)?;
                Ok(OwnedTimeInput::Int(
                    raw.into_iter().map(i128::from).collect(),
                    shape,
                ))
            }
            NcType::Int => {
                let raw = file_cloned.read_variable::<i32>(&full_path)?;
                Ok(OwnedTimeInput::Int(
                    raw.into_iter().map(i128::from).collect(),
                    shape,
                ))
            }
            NcType::UInt => {
                let raw = file_cloned.read_variable::<u32>(&full_path)?;
                Ok(OwnedTimeInput::Int(
                    raw.into_iter().map(i128::from).collect(),
                    shape,
                ))
            }
            _ => {
                let raw = file_cloned.read_variable_as_f64(&full_path)?;
                Ok(OwnedTimeInput::Float(raw.iter().copied().collect(), shape))
            }
        }
    })
    .map_err(nc_err_to_py)
}

fn resolve_var_time_kind(
    file: &NcFile,
    full_path: &str,
) -> PyResult<(CfTimeKind, CfCalendar, NcType, Vec<usize>)> {
    let var = file.variable(full_path).map_err(nc_err_to_py)?;
    let dtype = var.dtype.clone();
    let shape = var
        .shape()
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PyValueError::new_err("variable dimension exceeds usize"))?;
    let kind = netcdf_reader::cf::time_kind_from_variable(var)
        .map_err(nc_err_to_py)?
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "variable '{full_path}' does not carry CF time 'units'"
            ))
        })?;
    let calendar = match &kind {
        CfTimeKind::Since(tr) => tr.calendar,
        CfTimeKind::Duration(_) => CfCalendar::ProlepticGregorian,
        CfTimeKind::DayAsFormat => var
            .attribute("calendar")
            .and_then(|a| a.value.as_string())
            .map(|s| CfCalendar::parse(&s))
            .transpose()
            .map_err(nc_err_to_py)?
            .unwrap_or(CfCalendar::Standard),
    };
    Ok((kind, calendar, dtype, shape))
}

fn decode_var_kind_to_epoch(
    vals: &OwnedTimeInput,
    kind: &CfTimeKind,
    calendar: CfCalendar,
    req: EpochTimeUnitRequest,
    allow_rounding: bool,
) -> (&'static str, EpochDecodeOutcome) {
    match kind {
        CfTimeKind::Since(tr) => (
            "datetime64",
            vals.dispatch(
                |fs| decode_times_to_epoch(fs, tr, req, allow_rounding),
                |is| decode_times_i128_to_epoch(is, tr, req, allow_rounding),
            ),
        ),
        CfTimeKind::Duration(unit) => (
            "timedelta64",
            vals.dispatch(
                |fs| decode_timedeltas_to_epoch(fs, *unit, req, allow_rounding),
                |is| decode_timedeltas_i128_to_epoch(is, *unit, req, allow_rounding),
            ),
        ),
        CfTimeKind::DayAsFormat => (
            "datetime64",
            vals.dispatch(
                |fs| decode_day_as_format_to_epoch(fs, calendar, req, allow_rounding),
                |is| decode_day_as_format_i128_to_epoch(is, calendar, req, allow_rounding),
            ),
        ),
    }
}

pub(crate) fn decode_time_variable<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    threads: Option<usize>,
    time_unit: Option<&str>,
    allow_rounding: bool,
) -> PyResult<Py<PyTuple>> {
    let (kind, calendar, dtype, shape) = resolve_var_time_kind(file, &full_path)?;
    let meta = time_kind_to_dict(py, &kind)?;
    if matches!(kind, CfTimeKind::DayAsFormat) {
        meta.set_item("calendar", calendar_str(calendar))?;
    }
    let vals = read_variable_time_input(py, file, full_path, dtype, shape, threads)?;
    let val_shape = vals.shape();
    if let Some(raw_unit) = time_unit {
        let req = EpochTimeUnitRequest::parse(raw_unit).map_err(nc_err_to_py)?;
        let (prefix, outcome) =
            decode_var_kind_to_epoch(&vals, &kind, calendar, req, allow_rounding);
        let arr = outcome_to_py_array(py, outcome, prefix, val_shape)?;
        return Ok(PyTuple::new(py, [meta.into_any(), arr.into_bound(py)])?.unbind());
    }
    let decoded = match &kind {
        CfTimeKind::Since(tr) => vals
            .dispatch(
                |fs| decode_times_exact(fs, tr),
                |is| decode_times_i128_exact(is, tr),
            )
            .map_err(nc_err_to_py)?,
        CfTimeKind::DayAsFormat => vals
            .dispatch(
                |fs| decode_day_as_formats(fs, calendar),
                |is| decode_day_as_formats_i128(is, calendar),
            )
            .map_err(nc_err_to_py)?,
        CfTimeKind::Duration(_) => {
            return Err(PyValueError::new_err(
                "duration variables require time_unit ('s', 'ms', 'us', 'ns', or 'auto')",
            ));
        }
    };
    let nested = build_nested_tuples(py, &decoded, val_shape)?;
    Ok(PyTuple::new(py, [meta.into_any(), nested.into_bound(py)])?.unbind())
}

pub(crate) fn decode_time_variable_checked<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    threads: Option<usize>,
    time_unit: &str,
    allow_rounding: bool,
) -> PyResult<Py<PyTuple>> {
    let (kind, calendar, dtype, shape) = resolve_var_time_kind(file, &full_path)?;
    let req = EpochTimeUnitRequest::parse(time_unit).map_err(nc_err_to_py)?;
    let meta = time_kind_to_dict(py, &kind)?;
    if matches!(kind, CfTimeKind::DayAsFormat) {
        meta.set_item("calendar", calendar_str(calendar))?;
    }
    let vals = read_variable_time_input(py, file, full_path, dtype, shape, threads)?;
    let (prefix, outcome) = decode_var_kind_to_epoch(&vals, &kind, calendar, req, allow_rounding);
    let pair = outcome_to_py_pair(py, outcome, prefix, calendar, vals.shape())?;
    let pair_bound = pair.bind(py);
    Ok(PyTuple::new(
        py,
        [
            meta.into_any(),
            pair_bound.get_item(0)?,
            pair_bound.get_item(1)?,
        ],
    )?
    .unbind())
}

pub(crate) fn decode_wrf_times<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    time_unit: Option<&str>,
    allow_rounding: bool,
) -> PyResult<Py<PyAny>> {
    let file_cloned = Arc::clone(file);
    let dts = detach_scoped(py, None, move || file_cloned.cf_read_char_times(&full_path))
        .map_err(nc_err_to_py)?;
    if let Some(raw_unit) = time_unit {
        let req = EpochTimeUnitRequest::parse(raw_unit).map_err(nc_err_to_py)?;
        let calendar = dts
            .first()
            .map(|dt| dt.calendar)
            .unwrap_or(CfCalendar::Standard);
        let outcome = decode_datetimes_to_epoch(&dts, calendar, req, allow_rounding);
        return outcome_to_py_array(py, outcome, "datetime64", &[dts.len()]);
    }
    build_nested_tuples(py, &dts, &[dts.len()])
}

/// Decode numeric CF time offsets using pure-Rust calendar arithmetic.
///
/// When ``time_unit`` is ``None``, returns a list of
/// ``(year, month, day, hour, minute, second, nanosecond)`` tuples.
/// When ``time_unit`` is ``"s"``, ``"ms"``, ``"us"``, ``"ns"``, or ``"auto"``,
/// returns a packed NumPy ``datetime64[unit]`` array with zero tuple allocations.
#[pyfunction]
#[pyo3(signature = (values, units, calendar="standard", time_unit=None, allow_rounding=false))]
fn decode_cf_times<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    units: &str,
    calendar: &str,
    time_unit: Option<&str>,
    allow_rounding: bool,
) -> PyResult<Py<PyAny>> {
    let cal = CfCalendar::parse(calendar).map_err(nc_err_to_py)?;
    let time_ref = parse_time_units(units, cal).map_err(nc_err_to_py)?;
    let input = extract_time_input(py, values)?;
    if let Some(raw_unit) = time_unit {
        let req = EpochTimeUnitRequest::parse(raw_unit).map_err(nc_err_to_py)?;
        let outcome = input.dispatch(
            |fs| decode_times_to_epoch(fs, &time_ref, req, allow_rounding),
            |is| decode_times_i128_to_epoch(is, &time_ref, req, allow_rounding),
        );
        return outcome_to_py_array(py, outcome, "datetime64", input.shape());
    }
    let decoded = input
        .dispatch(
            |fs| decode_times_exact(fs, &time_ref),
            |is| decode_times_i128_exact(is, &time_ref),
        )
        .map_err(nc_err_to_py)?;
    build_nested_tuples(py, &decoded, input.shape())
}

/// Decode numeric CF time offsets into ``(datetime64_array | None, diagnostics)``.
#[pyfunction]
#[pyo3(signature = (values, units, calendar="standard", time_unit="ns", allow_rounding=false))]
fn decode_cf_datetime64<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    units: &str,
    calendar: &str,
    time_unit: &str,
    allow_rounding: bool,
) -> PyResult<Py<PyTuple>> {
    let cal = CfCalendar::parse(calendar).map_err(nc_err_to_py)?;
    let req = EpochTimeUnitRequest::parse(time_unit).map_err(nc_err_to_py)?;
    let time_ref = parse_time_units(units, cal).map_err(nc_err_to_py)?;
    let input = extract_time_input(py, values)?;
    let outcome = input.dispatch(
        |fs| decode_times_to_epoch(fs, &time_ref, req, allow_rounding),
        |is| decode_times_i128_to_epoch(is, &time_ref, req, allow_rounding),
    );
    outcome_to_py_pair(py, outcome, "datetime64", cal, input.shape())
}

/// Decode fixed-unit CF durations directly into a NumPy ``timedelta64[unit]`` array.
#[pyfunction]
#[pyo3(signature = (values, units, time_unit="ns", allow_rounding=false))]
fn decode_cf_timedeltas<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    units: &str,
    time_unit: &str,
    allow_rounding: bool,
) -> PyResult<Py<PyAny>> {
    let unit = parse_duration_unit(units, CfCalendar::ProlepticGregorian)?;
    let req = EpochTimeUnitRequest::parse(time_unit).map_err(nc_err_to_py)?;
    let input = extract_time_input(py, values)?;
    let outcome = input.dispatch(
        |fs| decode_timedeltas_to_epoch(fs, unit, req, allow_rounding),
        |is| decode_timedeltas_i128_to_epoch(is, unit, req, allow_rounding),
    );
    outcome_to_py_array(py, outcome, "timedelta64", input.shape())
}

/// Decode fixed-unit CF durations into ``(timedelta64_array | None, diagnostics)``.
#[pyfunction]
#[pyo3(signature = (values, units, time_unit="ns", allow_rounding=false))]
fn decode_cf_timedelta64<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    units: &str,
    time_unit: &str,
    allow_rounding: bool,
) -> PyResult<Py<PyTuple>> {
    let unit = parse_duration_unit(units, CfCalendar::ProlepticGregorian)?;
    let req = EpochTimeUnitRequest::parse(time_unit).map_err(nc_err_to_py)?;
    let input = extract_time_input(py, values)?;
    let outcome = input.dispatch(
        |fs| decode_timedeltas_to_epoch(fs, unit, req, allow_rounding),
        |is| decode_timedeltas_i128_to_epoch(is, unit, req, allow_rounding),
    );
    outcome_to_py_pair(
        py,
        outcome,
        "timedelta64",
        CfCalendar::ProlepticGregorian,
        input.shape(),
    )
}

/// Decode CDO ``"day as %Y%m%d.%f"`` absolute calendar values.
#[pyfunction]
#[pyo3(signature = (values, calendar="standard", time_unit=None, allow_rounding=false))]
fn decode_cf_day_as_format<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    calendar: &str,
    time_unit: Option<&str>,
    allow_rounding: bool,
) -> PyResult<Py<PyAny>> {
    let cal = CfCalendar::parse(calendar).map_err(nc_err_to_py)?;
    let input = extract_time_input(py, values)?;
    if let Some(raw_unit) = time_unit {
        let req = EpochTimeUnitRequest::parse(raw_unit).map_err(nc_err_to_py)?;
        let outcome = input.dispatch(
            |fs| decode_day_as_format_to_epoch(fs, cal, req, allow_rounding),
            |is| decode_day_as_format_i128_to_epoch(is, cal, req, allow_rounding),
        );
        return outcome_to_py_array(py, outcome, "datetime64", input.shape());
    }
    let decoded = input
        .dispatch(
            |fs| decode_day_as_formats(fs, cal),
            |is| decode_day_as_formats_i128(is, cal),
        )
        .map_err(nc_err_to_py)?;
    build_nested_tuples(py, &decoded, input.shape())
}

/// Classify a CF ``units`` attribute as ``since``, ``duration``, ``day_as_format``, or ``None``.
#[pyfunction]
#[pyo3(signature = (units, calendar="standard"))]
fn classify_cf_time_units<'py>(
    py: Python<'py>,
    units: &str,
    calendar: &str,
) -> PyResult<Option<Py<PyDict>>> {
    let cal = CfCalendar::parse(calendar).map_err(nc_err_to_py)?;
    match parse_time_kind(units, cal).map_err(nc_err_to_py)? {
        Some(kind) => Ok(Some(time_kind_to_dict(py, &kind)?.unbind())),
        None => Ok(None),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_cf_times, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cf_datetime64, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cf_timedeltas, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cf_timedelta64, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cf_day_as_format, m)?)?;
    m.add_function(wrap_pyfunction!(classify_cf_time_units, m)?)?;
    Ok(())
}
