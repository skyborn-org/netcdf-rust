//! CF time coordinate decoding.
//!
//! Parses time units strings like "days since 1970-01-01 00:00:00" and
//! converts numeric time values to exact CF calendar date-times.
//!
//! Supported calendars:
//! - standard (mixed Gregorian/Julian)
//! - proleptic_gregorian
//! - noleap / 365_day
//! - all_leap / 366_day
//! - 360_day
//! - julian
//!
//! All calendar arithmetic is implemented in pure Rust (no date-time crate).
//!
//! Reference: CF Conventions §4.4 "Time Coordinate"

use std::fmt;

use crate::error::{Error, Result};
use crate::types::{NcDimension, NcGroup, NcVariable};

/// Supported CF calendar types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfCalendar {
    /// Mixed Gregorian/Julian (default).
    Standard,
    /// Proleptic Gregorian (no Julian transition).
    ProlepticGregorian,
    /// No leap years, every year has 365 days.
    NoLeap,
    /// Every year has 366 days.
    AllLeap,
    /// Every month has 30 days (360 days/year).
    Day360,
    /// Julian calendar.
    Julian,
    /// CF-1.9 `none` calendar (no calendar arithmetic defined).
    None,
}

impl CfCalendar {
    /// Parse a calendar name from a CF `calendar` attribute value.
    ///
    /// Recognizes CF-1.9 `none` as [`CfCalendar::None`]. Other unrecognized
    /// names are rejected instead of being silently treated as `standard`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "standard" | "gregorian" => Ok(CfCalendar::Standard),
            "proleptic_gregorian" => Ok(CfCalendar::ProlepticGregorian),
            "noleap" | "365_day" => Ok(CfCalendar::NoLeap),
            "all_leap" | "366_day" => Ok(CfCalendar::AllLeap),
            "360_day" => Ok(CfCalendar::Day360),
            "julian" => Ok(CfCalendar::Julian),
            "none" => Ok(CfCalendar::None),
            other => Err(Error::InvalidData(format!(
                "unsupported CF calendar '{other}'"
            ))),
        }
    }
}

/// Time unit for CF time coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfTimeUnit {
    Nanoseconds,
    Microseconds,
    Milliseconds,
    Seconds,
    Minutes,
    Hours,
    Days,
    /// Fixed 7-day duration (used by `timedelta` units).
    Weeks,
    /// Bare `month`/`months` (CF-sanctioned only in `360_day` or legacy opt-in mode).
    Months,
    /// Bare `year`/`years` (CF-sanctioned only in `360_day` or legacy opt-in mode).
    Years,
    /// CF-1.9 `calendar_month`/`calendar_months` (integer calendar-month offsets).
    CalendarMonths,
    /// CF-1.9 `calendar_year`/`calendar_years` (12 calendar-month offsets).
    CalendarYears,
    /// CF-1.9 `common_year`/`common_years` (exact fixed 365 days).
    CommonYears,
    /// CF-1.9 `leap_year`/`leap_years` (exact fixed 366 days).
    LeapYears,
}

/// Classification of a CF time `units` attribute.
#[derive(Debug, Clone, PartialEq)]
pub enum CfTimeKind {
    /// Reference-epoch units (`<unit> since <epoch>`).
    Since(CfTimeRef),
    /// Plain duration / timedelta units (e.g., `"hours"`, `"days"`, `"seconds"`).
    Duration(CfTimeUnit),
    /// CDO absolute calendar encoding (`"day as %Y%m%d.%f"` or `"day as %Y%m%d"`).
    DayAsFormat,
}

/// A discovered CF time variable (1-D numeric, 0-D scalar, or rank-2 char `Times`).
#[derive(Debug, Clone)]
pub enum CfTimeVariable<'a> {
    Numeric {
        variable: &'a NcVariable,
        dimension: Option<&'a NcDimension>,
        kind: CfTimeKind,
    },
    Char {
        variable: &'a NcVariable,
        dimension: &'a NcDimension,
    },
}

/// Calendar date components for a CF date-time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl CfDate {
    pub fn new(year: i32, month: u8, day: u8) -> Self {
        Self { year, month, day }
    }
}

/// Time-of-day components for a CF date-time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfTimeOfDay {
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub nanosecond: u32,
}

impl CfTimeOfDay {
    pub fn new(hour: u8, minute: u8, second: u8, nanosecond: u32) -> Result<Self> {
        validate_time(hour, minute, second, nanosecond)?;
        Ok(Self {
            hour,
            minute,
            second,
            nanosecond,
        })
    }
}

/// Exact date-time in a CF calendar.
///
/// This type can represent calendar dates that the proleptic Gregorian
/// calendar cannot, such as `360_day` February 30 or `all_leap` February 29 in a Gregorian common year.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfDateTime {
    pub calendar: CfCalendar,
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub nanosecond: u32,
}

impl CfDateTime {
    pub fn new(calendar: CfCalendar, date: CfDate, time: CfTimeOfDay) -> Result<Self> {
        validate_date(calendar, date.year, date.month, date.day)?;
        Ok(Self {
            calendar,
            year: date.year,
            month: date.month,
            day: date.day,
            hour: time.hour,
            minute: time.minute,
            second: time.second,
            nanosecond: time.nanosecond,
        })
    }
}

impl fmt::Display for CfDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )?;
        if self.nanosecond != 0 {
            write!(f, ".{:09}", self.nanosecond)?;
        }
        Ok(())
    }
}

/// Parsed CF time reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfTimeRef {
    pub unit: CfTimeUnit,
    pub epoch: CfDateTime,
    pub calendar: CfCalendar,
}

/// A discovered CF time coordinate backed by a NetCDF coordinate variable.
#[derive(Debug, Clone)]
pub struct CfTimeCoordinate<'a> {
    /// The coordinate variable carrying CF time metadata.
    pub variable: &'a NcVariable,
    /// The dimension represented by the coordinate variable.
    pub dimension: &'a NcDimension,
    /// Parsed `units` and `calendar` metadata for decoding values.
    pub time_ref: CfTimeRef,
}

fn parse_fixed_or_cf_unit(
    unit_raw: &str,
    calendar: CfCalendar,
    allow_legacy: bool,
) -> Result<CfTimeUnit> {
    match unit_raw.trim().to_lowercase().as_str() {
        "nanosecond" | "nanoseconds" | "ns" => Ok(CfTimeUnit::Nanoseconds),
        "microsecond" | "microseconds" | "us" => Ok(CfTimeUnit::Microseconds),
        "millisecond" | "milliseconds" | "ms" => Ok(CfTimeUnit::Milliseconds),
        "second" | "seconds" | "sec" | "secs" | "s" => Ok(CfTimeUnit::Seconds),
        "minute" | "minutes" | "min" | "mins" => Ok(CfTimeUnit::Minutes),
        "hour" | "hours" | "hr" | "hrs" | "h" => Ok(CfTimeUnit::Hours),
        "day" | "days" | "d" => Ok(CfTimeUnit::Days),
        "week" | "weeks" => Ok(CfTimeUnit::Weeks),
        "calendar_month" | "calendar_months" => Ok(CfTimeUnit::CalendarMonths),
        "calendar_year" | "calendar_years" => Ok(CfTimeUnit::CalendarYears),
        "common_year" | "common_years" => Ok(CfTimeUnit::CommonYears),
        "leap_year" | "leap_years" => Ok(CfTimeUnit::LeapYears),
        "month" | "months" => {
            if calendar == CfCalendar::Day360 || allow_legacy {
                Ok(CfTimeUnit::Months)
            } else {
                Err(Error::InvalidData(format!(
                    "ambiguous CF time unit '{unit_raw}' is not allowed for calendar {calendar:?}; use 'calendar_months' (CF-1.9) or switch to '360_day'"
                )))
            }
        }
        "year" | "years" | "yr" | "yrs" => {
            if calendar == CfCalendar::Day360 || allow_legacy {
                Ok(CfTimeUnit::Years)
            } else {
                Err(Error::InvalidData(format!(
                    "ambiguous CF time unit '{unit_raw}' is not allowed for calendar {calendar:?}; use 'calendar_years' or 'common_years' (CF-1.9) or switch to '360_day'"
                )))
            }
        }
        u => Err(Error::InvalidData(format!(
            "unsupported CF time unit '{u}'"
        ))),
    }
}

/// Parse a CF time units string like "days since 1970-01-01 00:00:00".
///
/// Format: `<unit> since <date>[ <time>]`. Bare `month(s)` / `year(s)` / `yr(s)`
/// are accepted only for `360_day`; other calendars require CF-1.9 spellings
/// (`calendar_months`, `calendar_years`, `common_years`, `leap_years`).
pub fn parse_time_units(units: &str, calendar: CfCalendar) -> Result<CfTimeRef> {
    parse_time_units_inner(units, calendar, false)
}

/// Opt-in legacy parser accepting bare `month(s)` / `year(s)` as calendar offsets
/// outside `360_day`.
pub fn parse_time_units_legacy(units: &str, calendar: CfCalendar) -> Result<CfTimeRef> {
    parse_time_units_inner(units, calendar, true)
}

fn parse_time_units_inner(
    units: &str,
    calendar: CfCalendar,
    allow_legacy: bool,
) -> Result<CfTimeRef> {
    let (unit_text, epoch_text) = split_time_units(units)?;
    let unit = parse_fixed_or_cf_unit(unit_text, calendar, allow_legacy)?;
    let epoch = parse_epoch(epoch_text.trim(), calendar)?;

    Ok(CfTimeRef {
        unit,
        epoch,
        calendar,
    })
}

/// Classify a CF `units` string as reference-epoch (`since`), CDO `day as %Y%m%d.%f`,
/// or standalone duration (`timedelta`). Returns `Ok(None)` for non-time units.
pub fn parse_time_kind(units: &str, calendar: CfCalendar) -> Result<Option<CfTimeKind>> {
    let trimmed = units.trim();
    if contains_since_keyword(trimmed) {
        return parse_time_units(trimmed, calendar).map(|tr| Some(CfTimeKind::Since(tr)));
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "day as %y%m%d.%f" | "day as %y%m%d") {
        return Ok(Some(CfTimeKind::DayAsFormat));
    }
    match lower.as_str() {
        "nanosecond" | "nanoseconds" | "ns" | "microsecond" | "microseconds" | "us"
        | "millisecond" | "milliseconds" | "ms" | "second" | "seconds" | "sec" | "secs" | "s"
        | "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs" | "h" | "day"
        | "days" | "d" | "week" | "weeks" | "common_year" | "common_years" | "leap_year"
        | "leap_years" => {
            parse_fixed_or_cf_unit(&lower, calendar, false).map(|u| Some(CfTimeKind::Duration(u)))
        }
        _ => Ok(None),
    }
}

fn contains_since_keyword(units: &str) -> bool {
    units
        .split_whitespace()
        .any(|tok| tok.eq_ignore_ascii_case("since"))
}

pub(crate) fn parse_variable_calendar(var: &NcVariable) -> Result<CfCalendar> {
    var.attribute("calendar")
        .and_then(|attr| attr.value.as_string())
        .map(|value| CfCalendar::parse(&value))
        .transpose()
        .map(|opt| opt.unwrap_or(CfCalendar::Standard))
}

/// Parse CF time metadata from a variable.
///
/// Returns `Ok(None)` when the variable has no CF time units. Invalid CF time
/// units return an error so malformed time coordinates are not silently hidden.
pub fn time_ref_from_variable(var: &NcVariable) -> Result<Option<CfTimeRef>> {
    let Some(units) = var
        .attribute("units")
        .and_then(|attr| attr.value.as_string())
    else {
        return Ok(None);
    };

    if !contains_since_keyword(&units) {
        return Ok(None);
    }

    let calendar = parse_variable_calendar(var)?;
    parse_time_units(&units, calendar).map(Some)
}

/// Parse CDO/timedelta/since time classification from a variable.
pub fn time_kind_from_variable(var: &NcVariable) -> Result<Option<CfTimeKind>> {
    let Some(units) = var
        .attribute("units")
        .and_then(|attr| attr.value.as_string())
    else {
        return Ok(None);
    };
    let calendar = parse_variable_calendar(var)?;
    parse_time_kind(&units, calendar)
}

/// Returns `true` for WRF-style rank-2 `NC_CHAR` time variables such as `Times(Time, DateStrLen)`.
pub fn is_char_time_variable(var: &NcVariable) -> bool {
    if var.dtype != crate::types::NcType::Char || var.ndim() != 2 {
        return false;
    }
    if var.name.eq_ignore_ascii_case("times") {
        return true;
    }
    if crate::cf::axes::identify_axis(var) == crate::cf::axes::CfAxisType::T {
        return true;
    }
    var.dimensions
        .get(1)
        .is_some_and(|d| d.name.eq_ignore_ascii_case("datestrlen"))
}

fn is_non_coord_time_candidate(var: &NcVariable) -> bool {
    use crate::cf::axes::{identify_axis, CfAxisType};
    if var.dtype == crate::types::NcType::Char || var.dtype == crate::types::NcType::String {
        return false;
    }
    // Honor `identify_axis` precedence: an explicit `axis="X"`/`"Y"`/`"Z"` overrides `units`.
    match identify_axis(var) {
        CfAxisType::X | CfAxisType::Y | CfAxisType::Z => return false,
        CfAxisType::T => return true,
        CfAxisType::Unknown => {}
    }
    var.attribute("units")
        .and_then(|a| a.value.as_string())
        .is_some_and(|u| contains_since_keyword(&u))
}

/// Discover CF time coordinate variables in a group, isolating malformed variables.
///
/// Considers true 1-D coordinate variables as well as 1-D non-coordinate time
/// variables (e.g., WRF `XTIME(Time)` or variables flagged with `axis = "T"` /
/// `standard_name = "time"`), using the precedence of [`crate::cf::identify_axis`].
/// Malformed time metadata on one variable does not prevent discovering valid
/// time coordinates on sibling variables.
/// Use [`discover_time_coordinates_with_errors`] to inspect skipped errors.
pub fn discover_time_coordinates(group: &NcGroup) -> Result<Vec<CfTimeCoordinate<'_>>> {
    Ok(discover_time_coordinates_with_errors(group).0)
}

/// Result pair for group time-coordinate discovery with isolated per-variable errors.
pub type CfTimeCoordinatesWithErrors<'a> = (Vec<CfTimeCoordinate<'a>>, Vec<(String, Error)>);

/// Result pair for group time-variable discovery with isolated per-variable errors.
pub type CfTimeVariablesWithErrors<'a> = (Vec<CfTimeVariable<'a>>, Vec<(String, Error)>);

/// Discover 1-D CF time coordinate variables in a group and return per-variable parse errors.
pub fn discover_time_coordinates_with_errors(group: &NcGroup) -> CfTimeCoordinatesWithErrors<'_> {
    let mut coordinates = Vec::new();
    let mut errors = Vec::new();
    for variable in &group.variables {
        let Some(dimension) = (if let Some(dim) = variable.coordinate_dimension() {
            Some(dim)
        } else if variable.ndim() == 1 && is_non_coord_time_candidate(variable) {
            variable.dimensions.first()
        } else {
            None
        }) else {
            continue;
        };

        let time_ref = match time_ref_from_variable(variable) {
            Ok(Some(time_ref)) => time_ref,
            Ok(None) => continue,
            Err(err) => {
                errors.push((variable.name.clone(), err));
                continue;
            }
        };
        coordinates.push(CfTimeCoordinate {
            variable,
            dimension,
            time_ref,
        });
    }
    (coordinates, errors)
}

/// Discover all CF time variables in a group: 1-D numeric (`since`, CDO `day as`,
/// `timedelta`), 0-D scalar time, and rank-2 WRF `Times(Time, DateStrLen)` char variables.
pub fn discover_time_variables(group: &NcGroup) -> CfTimeVariablesWithErrors<'_> {
    let mut found = Vec::new();
    let mut errors = Vec::new();

    for variable in &group.variables {
        if is_char_time_variable(variable) {
            if let Some(dim) = variable.dimensions.first() {
                found.push(CfTimeVariable::Char {
                    variable,
                    dimension: dim,
                });
            }
            continue;
        }
        if variable.ndim() > 1
            || (!is_non_coord_time_candidate(variable) && !variable.is_coordinate_variable())
        {
            continue;
        }
        if variable.dtype == crate::types::NcType::Char
            || variable.dtype == crate::types::NcType::String
        {
            continue;
        }
        match time_kind_from_variable(variable) {
            Ok(Some(kind)) => found.push(CfTimeVariable::Numeric {
                variable,
                dimension: variable.dimensions.first(),
                kind,
            }),
            Ok(None) => {}
            Err(err) => errors.push((variable.name.clone(), err)),
        }
    }
    (found, errors)
}

/// Detect forecast `(reference_time, step)` pairs such as ERA5 `time` + `step`.
pub fn discover_forecast_time_pair(group: &NcGroup) -> Option<(&NcVariable, &NcVariable)> {
    let ref_var = group.variables.iter().find(|v| {
        v.attribute("standard_name")
            .and_then(|a| a.value.as_string())
            .is_some_and(|s| s.trim() == "forecast_reference_time")
            || v.name == "time"
    })?;
    let step_var = group.variables.iter().find(|v| {
        v.name != ref_var.name
            && (v
                .attribute("standard_name")
                .and_then(|a| a.value.as_string())
                .is_some_and(|s| s.trim() == "forecast_period")
                || v.name == "step")
    })?;
    Some((ref_var, step_var))
}

/// Discover the CF time coordinate used by a variable, if one exists.
///
/// Prefers a true coordinate variable named after the dimension, then falls
/// back to a 1-D non-coordinate time variable (e.g., WRF `XTIME(Time)`).
pub fn discover_variable_time_coordinate<'a>(
    var: &NcVariable,
    group: &'a NcGroup,
) -> Result<Option<CfTimeCoordinate<'a>>> {
    for dimension in var.dimensions() {
        if let Some(variable) = group.coordinate_variable(&dimension.name) {
            if let Some(time_ref) = time_ref_from_variable(variable)? {
                if let Some(coordinate_dimension) = variable.coordinate_dimension() {
                    return Ok(Some(CfTimeCoordinate {
                        variable,
                        dimension: coordinate_dimension,
                        time_ref,
                    }));
                }
            }
        }
        for variable in &group.variables {
            if variable.ndim() == 1
                && !variable.is_coordinate_variable()
                && variable
                    .dimensions
                    .first()
                    .is_some_and(|d| d.name == dimension.name)
                && is_non_coord_time_candidate(variable)
            {
                if let Some(time_ref) = time_ref_from_variable(variable)? {
                    if let Some(dim) = variable.dimensions.first() {
                        return Ok(Some(CfTimeCoordinate {
                            variable,
                            dimension: dim,
                            time_ref,
                        }));
                    }
                }
            }
        }
    }

    Ok(None)
}

fn split_time_units(units: &str) -> Result<(&str, &str)> {
    let trimmed = units.trim();
    let lower = trimmed.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if lower.get(start..pos) == Some("since") {
            let unit = trimmed.get(..start).unwrap_or("").trim();
            let epoch = trimmed.get(pos..).unwrap_or("").trim();
            if !unit.is_empty() && !epoch.is_empty() {
                return Ok((unit, epoch));
            }
            break;
        }
    }
    Err(Error::InvalidData(format!(
        "invalid CF time units '{units}': expected '<unit> since <date>'"
    )))
}

/// Parse the epoch date/time string in a calendar-aware way, applying any
/// trailing timezone designator (`Z`, `UTC`, `GMT`, `±hh`, `±hhmm`, `±hh:mm`)
/// so the returned epoch is the UTC instant per udunits/CF rules.
fn parse_epoch(s: &str, calendar: CfCalendar) -> Result<CfDateTime> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidData("CF epoch is empty".into()));
    }

    let (date_part, time_part) = split_epoch_date_time(trimmed);
    let (year, month, day) = parse_date(date_part)?;
    let (time, tz_offset_nanos) = match time_part {
        Some(time_and_tz) => {
            let (time_str, tz_offset) = split_time_and_tz(time_and_tz)?;
            (parse_time_of_day(time_str)?, tz_offset)
        }
        None => (CfTimeOfDay::new(0, 0, 0, 0)?, 0),
    };

    let local = CfDateTime::new(calendar, CfDate::new(year, month, day), time)?;
    if tz_offset_nanos == 0 {
        return Ok(local);
    }
    if calendar == CfCalendar::None {
        let shifted = add_nanoseconds(
            CfDateTime::new(
                CfCalendar::ProlepticGregorian,
                CfDate::new(year, month, day),
                time,
            )?,
            -tz_offset_nanos,
        )?;
        return Ok(CfDateTime {
            calendar: CfCalendar::None,
            ..shifted
        });
    }
    add_nanoseconds(local, -tz_offset_nanos)
}

/// Decode a numeric time value to an exact CF calendar date-time.
pub fn decode_time_exact(value: f64, time_ref: &CfTimeRef) -> Result<CfDateTime> {
    if time_ref.calendar == CfCalendar::None {
        return Err(Error::InvalidData(
            "cannot decode calendar date-times for CF calendar 'none'".into(),
        ));
    }
    let offset = offset_from_value(value, time_ref.unit, time_ref.calendar)?;
    add_offset(time_ref.epoch, offset)
}

/// Decode numeric time values to exact CF calendar date-times.
pub fn decode_times_exact(values: &[f64], time_ref: &CfTimeRef) -> Result<Vec<CfDateTime>> {
    values
        .iter()
        .map(|&value| decode_time_exact(value, time_ref))
        .collect()
}

/// Decode numeric values using the exact CF time metadata on a variable.
pub fn decode_time_coordinate_values_exact(
    var: &NcVariable,
    values: &[f64],
) -> Result<Option<Vec<CfDateTime>>> {
    let Some(time_ref) = time_ref_from_variable(var)? else {
        return Ok(None);
    };
    decode_times_exact(values, &time_ref).map(Some)
}

/// Decode a single WRF/ISO timestamp string (`YYYY-MM-DD_hh:mm:ss`,
/// `YYYY-MM-DD hh:mm:ss`, ISO `T`/`t`, optional fraction/TZ, or `YYYY-MM-DD`).
pub fn parse_datetime_string(raw: &str, calendar: CfCalendar) -> Result<CfDateTime> {
    if calendar == CfCalendar::None {
        return Err(Error::InvalidData(
            "cannot decode calendar date-times for CF calendar 'none'".into(),
        ));
    }
    let normalized = raw.trim_end_matches(['\0', ' ']).trim();
    if normalized.is_empty() {
        return Err(Error::InvalidData("empty CF timestamp string".into()));
    }
    // Accept WRF underscore separator between date and time (`2000-01-24_00:00:00`).
    let replaced;
    let candidate = if let Some((date_part, rest)) = normalized.split_once('_') {
        replaced = format!("{date_part} {rest}");
        replaced.as_str()
    } else {
        normalized
    };
    parse_epoch(candidate, calendar)
}

/// Decode WRF-style rank-2 `NC_CHAR` timestamps (e.g., `Times(Time, DateStrLen)`)
/// supporting `_`, space, ISO `T`, and trailing NUL/space padding for any `DateStrLen`.
pub fn decode_char_times(var: &NcVariable, bytes: &[u8]) -> Result<Vec<CfDateTime>> {
    if var.dtype != crate::types::NcType::Char {
        return Err(Error::TypeMismatch {
            expected: "Char".to_string(),
            actual: format!("{:?}", var.dtype),
        });
    }
    if var.ndim() != 2 {
        return Err(Error::InvalidData(format!(
            "char time variable '{}' must have rank 2, got {}",
            var.name,
            var.ndim()
        )));
    }
    let calendar = parse_variable_calendar(var)?;
    let n_times =
        crate::types::checked_usize_from_u64(var.dimensions[0].size, "char time record count")?;
    let str_len =
        crate::types::checked_usize_from_u64(var.dimensions[1].size, "char time string length")?;
    if n_times == 0 {
        return Ok(Vec::new());
    }
    if str_len == 0 {
        return Err(Error::InvalidData(format!(
            "char time variable '{}' has zero string length",
            var.name
        )));
    }
    let expected = n_times
        .checked_mul(str_len)
        .ok_or_else(|| Error::InvalidData("char time byte size overflows usize".into()))?;
    if bytes.len() < expected {
        return Err(Error::InvalidData(format!(
            "char time variable '{}' data too short: need {expected} bytes, have {}",
            var.name,
            bytes.len()
        )));
    }
    bytes[..expected]
        .chunks_exact(str_len)
        .map(|row| {
            let text = crate::text::decode_bytes_lossless(row, None);
            parse_datetime_string(&text, calendar)
        })
        .collect()
}

/// Decode string timestamps (e.g., NetCDF-4 fixed-length or vlen string `Times`).
pub fn decode_string_times(strings: &[String], calendar: CfCalendar) -> Result<Vec<CfDateTime>> {
    strings
        .iter()
        .map(|s| parse_datetime_string(s, calendar))
        .collect()
}

/// Decode a CDO `"day as %Y%m%d.%f"` value into an exact [`CfDateTime`].
pub fn decode_day_as_format(value: f64, calendar: CfCalendar) -> Result<CfDateTime> {
    if calendar == CfCalendar::None {
        return Err(Error::InvalidData(
            "cannot decode CDO day-as-format values for CF calendar 'none'".into(),
        ));
    }
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidData(format!(
            "invalid CDO day-as-format value {value}"
        )));
    }
    let whole = value.trunc();
    let ymd = integer_i64(whole, "CDO day-as-format date")?;
    let year = checked_i32(i128::from(ymd / 10_000), "CDO day-as-format year")?;
    let month = ((ymd / 100) % 100) as u8;
    let day = (ymd % 100) as u8;
    let base = CfDateTime::new(
        calendar,
        CfDate::new(year, month, day),
        CfTimeOfDay::new(0, 0, 0, 0)?,
    )?;
    let frac_nanos = scaled_fraction_to_nanos(value.fract(), NANOS_PER_DAY, "CDO day fraction")?;
    add_nanoseconds(base, frac_nanos)
}

/// Decode a fixed-unit duration (`timedelta`) value into exact signed nanoseconds.
pub fn decode_timedelta(value: f64, unit: CfTimeUnit) -> Result<i128> {
    if !value.is_finite() {
        return Err(Error::InvalidData(format!(
            "CF timedelta value {value} is not finite"
        )));
    }
    let scale = fixed_unit_nanos(unit)?;
    scaled_value_to_nanos(value, scale, "CF timedelta")
}

/// Decode a slice of fixed-unit duration (`timedelta`) values into exact signed nanoseconds.
pub fn decode_timedeltas(values: &[f64], unit: CfTimeUnit) -> Result<Vec<i128>> {
    values.iter().map(|&v| decode_timedelta(v, unit)).collect()
}

pub(crate) fn fixed_unit_nanos(unit: CfTimeUnit) -> Result<i128> {
    match unit {
        CfTimeUnit::Nanoseconds => Ok(1),
        CfTimeUnit::Microseconds => Ok(NANOS_PER_MICRO),
        CfTimeUnit::Milliseconds => Ok(NANOS_PER_MILLI),
        CfTimeUnit::Seconds => Ok(NANOS_PER_SECOND),
        CfTimeUnit::Minutes => Ok(NANOS_PER_MINUTE),
        CfTimeUnit::Hours => Ok(NANOS_PER_HOUR),
        CfTimeUnit::Days => Ok(NANOS_PER_DAY),
        CfTimeUnit::Weeks => Ok(7 * NANOS_PER_DAY),
        CfTimeUnit::CommonYears => Ok(365 * NANOS_PER_DAY),
        CfTimeUnit::LeapYears => Ok(366 * NANOS_PER_DAY),
        CfTimeUnit::Months
        | CfTimeUnit::Years
        | CfTimeUnit::CalendarMonths
        | CfTimeUnit::CalendarYears => Err(Error::InvalidData(format!(
            "CF time unit {unit:?} has variable duration and cannot convert to fixed nanoseconds"
        ))),
    }
}

pub(crate) const NANOS_PER_MICRO: i128 = 1_000;
pub(crate) const NANOS_PER_MILLI: i128 = 1_000_000;
pub(crate) const NANOS_PER_SECOND: i128 = 1_000_000_000;
pub(crate) const NANOS_PER_MINUTE: i128 = 60 * NANOS_PER_SECOND;
pub(crate) const NANOS_PER_HOUR: i128 = 60 * NANOS_PER_MINUTE;
pub(crate) const NANOS_PER_DAY: i128 = 24 * NANOS_PER_HOUR;

const COMMON_MONTH_LENGTHS: [u8; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const LEAP_MONTH_LENGTHS: [u8; 12] = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const DAY360_MONTH_LENGTHS: [u8; 12] = [30; 12];
const STANDARD_LAST_JULIAN: (i32, u8, u8) = (1582, 10, 4);
pub(crate) const STANDARD_FIRST_GREGORIAN: (i32, u8, u8) = (1582, 10, 15);

#[derive(Debug, Clone, Copy)]
struct CalendarOffset {
    months: i64,
    nanoseconds: i128,
}

fn split_epoch_date_time(s: &str) -> (&str, Option<&str>) {
    let Some(idx) = s.find(|c: char| c.is_whitespace() || c == 'T' || c == 't') else {
        return (s.trim(), None);
    };
    let date = s.get(..idx).unwrap_or("").trim();
    let rest = s
        .get(idx..)
        .and_then(|tail| tail.chars().next().map(|ch| &tail[ch.len_utf8()..]))
        .map(str::trim)
        .filter(|time| !time.is_empty());
    (date, rest)
}

/// Split a trailing timezone designator off the time-of-day field and return
/// `(time_without_tz, offset_east_of_utc_in_nanoseconds)`.
fn split_time_and_tz(s: &str) -> Result<(&str, i128)> {
    let trimmed = s.trim();
    if let Some((head, tail)) = trimmed.rsplit_once(char::is_whitespace) {
        let offset = parse_tz_suffix(tail)?;
        return Ok((head.trim_end(), offset));
    }

    // Handle attached zone suffixes like `00:00:00Z`, `00:00:00.5+05:30`, `00:00:00UTC`.
    if let Some(prefix) = trimmed
        .strip_suffix('Z')
        .or_else(|| trimmed.strip_suffix('z'))
    {
        return Ok((prefix, 0));
    }
    if let Some(split_at) = trimmed.len().checked_sub(3) {
        if let (Some(prefix), Some(suffix)) = (trimmed.get(..split_at), trimmed.get(split_at..)) {
            if (suffix.eq_ignore_ascii_case("UTC") || suffix.eq_ignore_ascii_case("GMT"))
                && prefix.bytes().last().is_some_and(|b| b.is_ascii_digit())
            {
                return Ok((prefix, 0));
            }
        }
    }
    if let Some(pos) = trimmed.rfind(['+', '-']) {
        let offset = parse_tz_suffix(&trimmed[pos..])?;
        return Ok((&trimmed[..pos], offset));
    }

    Ok((trimmed, 0))
}

/// Parse a timezone suffix: `Z`, `UTC`, `GMT` (case-insensitive), or
/// `±h`, `±hh`, `±hhmm`, `±h:mm`, `±hh:mm`.
fn parse_tz_suffix(tz: &str) -> Result<i128> {
    let tz = tz.trim();
    if tz.eq_ignore_ascii_case("Z")
        || tz.eq_ignore_ascii_case("UTC")
        || tz.eq_ignore_ascii_case("GMT")
    {
        return Ok(0);
    }

    let (sign, rest) = if let Some(rest) = tz.strip_prefix('+') {
        (1i128, rest)
    } else if let Some(rest) = tz.strip_prefix('-') {
        (-1i128, rest)
    } else {
        return Err(Error::InvalidData(format!(
            "cannot parse CF epoch timezone '{tz}'"
        )));
    };

    let (hours, minutes): (i128, i128) = if let Some((h, m)) = rest.split_once(':') {
        if !(1..=2).contains(&h.len())
            || m.len() != 2
            || !h.bytes().all(|b| b.is_ascii_digit())
            || !m.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(Error::InvalidData(format!(
                "cannot parse CF epoch timezone '{tz}'"
            )));
        }
        (
            h.parse::<i128>().map_err(|_| {
                Error::InvalidData(format!("cannot parse CF epoch timezone '{tz}'"))
            })?,
            m.parse::<i128>().map_err(|_| {
                Error::InvalidData(format!("cannot parse CF epoch timezone '{tz}'"))
            })?,
        )
    } else if rest.len() == 4 && rest.bytes().all(|b| b.is_ascii_digit()) {
        (
            rest[..2].parse::<i128>().map_err(|_| {
                Error::InvalidData(format!("cannot parse CF epoch timezone '{tz}'"))
            })?,
            rest[2..].parse::<i128>().map_err(|_| {
                Error::InvalidData(format!("cannot parse CF epoch timezone '{tz}'"))
            })?,
        )
    } else if (1..=2).contains(&rest.len()) && rest.bytes().all(|b| b.is_ascii_digit()) {
        (
            rest.parse::<i128>().map_err(|_| {
                Error::InvalidData(format!("cannot parse CF epoch timezone '{tz}'"))
            })?,
            0,
        )
    } else {
        return Err(Error::InvalidData(format!(
            "cannot parse CF epoch timezone '{tz}'"
        )));
    };

    if hours > 23 || minutes > 59 {
        return Err(Error::InvalidData(format!(
            "CF epoch timezone offset out of range: '{tz}'"
        )));
    }

    Ok(sign * (hours * NANOS_PER_HOUR + minutes * NANOS_PER_MINUTE))
}

fn parse_date(s: &str) -> Result<(i32, u8, u8)> {
    // Support compact `YYYYMMDD` dates without separators.
    if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
        let year = s[..4]
            .parse::<i32>()
            .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch year '{}'", &s[..4])))?;
        let month = s[4..6].parse::<u8>().map_err(|_| {
            Error::InvalidData(format!("cannot parse CF epoch month '{}'", &s[4..6]))
        })?;
        let day = s[6..8]
            .parse::<u8>()
            .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch day '{}'", &s[6..8])))?;
        return Ok((year, month, day));
    }

    let (year_month, day) = s
        .rsplit_once('-')
        .ok_or_else(|| Error::InvalidData(format!("cannot parse CF epoch date '{}'", s)))?;
    let (year, month) = year_month
        .rsplit_once('-')
        .ok_or_else(|| Error::InvalidData(format!("cannot parse CF epoch date '{}'", s)))?;

    let year = year
        .parse::<i32>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch year '{}'", year)))?;
    let month = month
        .parse::<u8>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch month '{}'", month)))?;
    let day = day
        .parse::<u8>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch day '{}'", day)))?;

    Ok((year, month, day))
}

fn parse_time_of_day(s: &str) -> Result<CfTimeOfDay> {
    let parts: Vec<&str> = s.split(':').collect();
    if !(2..=3).contains(&parts.len()) {
        return Err(Error::InvalidData(format!(
            "cannot parse CF epoch time '{}'",
            s
        )));
    }

    let hour = parts[0]
        .parse::<u8>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch hour '{}'", parts[0])))?;
    let minute = parts[1]
        .parse::<u8>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch minute '{}'", parts[1])))?;

    let (second, nanosecond) = if parts.len() == 3 {
        parse_seconds(parts[2])?
    } else {
        (0, 0)
    };

    CfTimeOfDay::new(hour, minute, second, nanosecond)
}

fn parse_seconds(s: &str) -> Result<(u8, u32)> {
    let (seconds, fraction) = match s.split_once('.') {
        Some((seconds, fraction)) => (seconds, Some(fraction)),
        None => (s, None),
    };
    let second = seconds
        .parse::<u8>()
        .map_err(|_| Error::InvalidData(format!("cannot parse CF epoch second '{}'", seconds)))?;
    let nanosecond = match fraction {
        Some("") => {
            return Err(Error::InvalidData(format!(
                "cannot parse CF epoch fractional second '{}'",
                s
            )));
        }
        Some(frac) if frac.len() <= 9 && frac.bytes().all(|byte| byte.is_ascii_digit()) => {
            let mut nanos = frac.parse::<u32>().map_err(|_| {
                Error::InvalidData(format!(
                    "cannot parse CF epoch fractional second '{}'",
                    frac
                ))
            })?;
            for _ in frac.len()..9 {
                nanos *= 10;
            }
            nanos
        }
        Some(frac) => {
            return Err(Error::InvalidData(format!(
                "CF epoch fractional second '{}' exceeds nanosecond precision",
                frac
            )));
        }
        None => 0,
    };
    Ok((second, nanosecond))
}

fn validate_date(calendar: CfCalendar, year: i32, month: u8, day: u8) -> Result<()> {
    if !(1..=12).contains(&month) {
        return Err(Error::InvalidData(format!(
            "invalid {:?} month {}",
            calendar, month
        )));
    }
    let max_day = month_length(calendar, year as i128, month);
    if day == 0 || day > max_day {
        return Err(Error::InvalidData(format!(
            "invalid {:?} date {:04}-{:02}-{:02}",
            calendar, year, month, day
        )));
    }
    if calendar == CfCalendar::Standard
        && compare_ymd((year, month, day), STANDARD_LAST_JULIAN).is_gt()
        && compare_ymd((year, month, day), STANDARD_FIRST_GREGORIAN).is_lt()
    {
        return Err(Error::InvalidData(format!(
            "invalid standard calendar date in Gregorian reform gap {:04}-{:02}-{:02}",
            year, month, day
        )));
    }
    Ok(())
}

fn validate_time(hour: u8, minute: u8, second: u8, nanosecond: u32) -> Result<()> {
    if hour > 23 || minute > 59 || second > 59 || nanosecond >= 1_000_000_000 {
        return Err(Error::InvalidData(format!(
            "invalid CF time {:02}:{:02}:{:02}.{:09}",
            hour, minute, second, nanosecond
        )));
    }
    Ok(())
}

fn offset_from_value(value: f64, unit: CfTimeUnit, calendar: CfCalendar) -> Result<CalendarOffset> {
    if !value.is_finite() {
        return Err(Error::InvalidData(format!(
            "CF time value {} is not finite",
            value
        )));
    }

    let nanos = |scale: i128, context: &str| -> Result<CalendarOffset> {
        Ok(CalendarOffset {
            months: 0,
            nanoseconds: scaled_value_to_nanos(value, scale, context)?,
        })
    };

    match unit {
        CfTimeUnit::Nanoseconds => nanos(1, "CF nanoseconds offset"),
        CfTimeUnit::Microseconds => nanos(NANOS_PER_MICRO, "CF microseconds offset"),
        CfTimeUnit::Milliseconds => nanos(NANOS_PER_MILLI, "CF milliseconds offset"),
        CfTimeUnit::Seconds => nanos(NANOS_PER_SECOND, "CF seconds offset"),
        CfTimeUnit::Minutes => nanos(NANOS_PER_MINUTE, "CF minutes offset"),
        CfTimeUnit::Hours => nanos(NANOS_PER_HOUR, "CF hours offset"),
        CfTimeUnit::Days => nanos(NANOS_PER_DAY, "CF days offset"),
        CfTimeUnit::Weeks => nanos(7 * NANOS_PER_DAY, "CF weeks offset"),
        CfTimeUnit::CommonYears => nanos(365 * NANOS_PER_DAY, "CF common_years offset"),
        CfTimeUnit::LeapYears => nanos(366 * NANOS_PER_DAY, "CF leap_years offset"),
        CfTimeUnit::Months | CfTimeUnit::CalendarMonths => {
            calendar_months(value, 1, calendar, "CF month offset")
        }
        CfTimeUnit::Years | CfTimeUnit::CalendarYears => {
            calendar_months(value, 12, calendar, "CF year offset")
        }
    }
}

/// Offset expressed in calendar months (`months_per_unit` months per value).
///
/// Integer values shift the calendar month index directly. Fractional values
/// have an exact meaning only in `360_day`, where a month is 30 days.
fn calendar_months(
    value: f64,
    months_per_unit: i64,
    calendar: CfCalendar,
    context: &str,
) -> Result<CalendarOffset> {
    if value.fract() == 0.0 {
        let units = integer_i64(value, context)?;
        let months = units
            .checked_mul(months_per_unit)
            .ok_or_else(|| Error::InvalidData(format!("{context} is out of range")))?;
        return Ok(CalendarOffset {
            months,
            nanoseconds: 0,
        });
    }
    if calendar != CfCalendar::Day360 {
        return Err(Error::InvalidData(format!(
            "fractional {context} is exact only for the 360_day calendar, got {calendar:?}"
        )));
    }
    let scale = i128::from(months_per_unit)
        .checked_mul(30)
        .and_then(|days| days.checked_mul(NANOS_PER_DAY))
        .ok_or_else(|| Error::InvalidData(format!("{context} is out of range")))?;
    Ok(CalendarOffset {
        months: 0,
        nanoseconds: scaled_value_to_nanos(value, scale, context)?,
    })
}

/// Convert `value * scale` to exact rounded `i128` nanoseconds without losing
/// low bits when `value * scale` exceeds IEEE-754 `f64`'s 53-bit significand.
pub(crate) fn scaled_value_to_nanos(value: f64, scale: i128, context: &str) -> Result<i128> {
    let whole = integer_to_i128(value.trunc(), context)?;
    let whole_nanos = whole
        .checked_mul(scale)
        .ok_or_else(|| Error::InvalidData(format!("{context} is out of range")))?;
    let frac_nanos = scaled_fraction_to_nanos(value.fract(), scale, context)?;
    whole_nanos
        .checked_add(frac_nanos)
        .ok_or_else(|| Error::InvalidData(format!("{context} is out of range")))
}

/// Multiply a fractional `f64` (`|frac| < 1.0`) by a non-negative integer
/// `scale` using exact IEEE-754 dyadic decomposition, rounding half away from zero.
fn scaled_fraction_to_nanos(frac: f64, scale: i128, context: &str) -> Result<i128> {
    if frac == 0.0 {
        return Ok(0);
    }
    let scale_abs = u128::try_from(scale)
        .map_err(|_| Error::InvalidData(format!("{context} scale must be non-negative")))?;
    let bits = frac.to_bits();
    let negative = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (sig, exp): (u128, i32) = if exp_bits == 0 {
        (u128::from(frac_bits), -1022 - 52)
    } else {
        (u128::from(frac_bits | (1u64 << 52)), exp_bits - 1023 - 52)
    };
    let shift = (-exp) as u32;
    // `sig < 2^53` and `scale_abs <= 3.2e16 < 2^55`, so `sig * scale_abs < 2^108`.
    let prod = sig
        .checked_mul(scale_abs)
        .ok_or_else(|| Error::InvalidData(format!("{context} is out of range")))?;
    let mag = if shift == 0 {
        prod
    } else if shift > 127 {
        0
    } else {
        let q = prod >> shift;
        let rem = prod & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem >= half {
            q + 1
        } else {
            q
        }
    };
    let mag_i128 = i128::try_from(mag)
        .map_err(|_| Error::InvalidData(format!("{context} is out of range")))?;
    Ok(if negative { -mag_i128 } else { mag_i128 })
}

fn integer_to_i128(value: f64, context: &str) -> Result<i128> {
    if !value.is_finite() || value < i128::MIN as f64 || value >= -(i128::MIN as f64) {
        return Err(Error::InvalidData(format!("{context} is out of range")));
    }
    Ok(value as i128)
}

fn rounded_i128(value: f64, context: &str) -> Result<i128> {
    integer_to_i128(value.round(), context)
}

fn integer_i64(value: f64, context: &str) -> Result<i64> {
    if value.fract() != 0.0 {
        return Err(Error::InvalidData(format!("{context} must be an integer")));
    }
    let integer = rounded_i128(value, context)?;
    i64::try_from(integer).map_err(|_| Error::InvalidData(format!("{context} is out of range")))
}

fn add_offset(epoch: CfDateTime, offset: CalendarOffset) -> Result<CfDateTime> {
    let epoch = if offset.months == 0 {
        epoch
    } else {
        add_months(epoch, offset.months)?
    };

    add_nanoseconds(epoch, offset.nanoseconds)
}

fn add_months(epoch: CfDateTime, months: i64) -> Result<CfDateTime> {
    let month_index = epoch.year as i128 * 12 + i128::from(epoch.month - 1) + i128::from(months);
    let year = floor_div(month_index, 12);
    let month = (month_index - year * 12 + 1) as u8;
    let year = checked_i32(year, "CF month offset year")?;

    CfDateTime::new(
        epoch.calendar,
        CfDate::new(year, month, epoch.day),
        CfTimeOfDay::new(epoch.hour, epoch.minute, epoch.second, epoch.nanosecond)?,
    )
}

pub(crate) fn add_nanoseconds(epoch: CfDateTime, nanoseconds: i128) -> Result<CfDateTime> {
    let time_nanos = i128::from(epoch.hour) * NANOS_PER_HOUR
        + i128::from(epoch.minute) * NANOS_PER_MINUTE
        + i128::from(epoch.second) * NANOS_PER_SECOND
        + i128::from(epoch.nanosecond);
    let total_nanos = time_nanos
        .checked_add(nanoseconds)
        .ok_or_else(|| Error::InvalidData("CF time offset exceeds i128 capacity".into()))?;
    let day_delta = floor_div(total_nanos, NANOS_PER_DAY);
    let nanos_of_day = total_nanos - day_delta * NANOS_PER_DAY;

    let day_number = day_number_from_date(epoch.calendar, epoch.year, epoch.month, epoch.day)?
        .checked_add(day_delta)
        .ok_or_else(|| Error::InvalidData("CF date offset exceeds i128 capacity".into()))?;
    let (year, month, day) = date_from_day_number(epoch.calendar, day_number)?;
    let (hour, minute, second, nanosecond) = split_nanos_of_day(nanos_of_day);

    CfDateTime::new(
        epoch.calendar,
        CfDate::new(year, month, day),
        CfTimeOfDay::new(hour, minute, second, nanosecond)?,
    )
}

fn split_nanos_of_day(nanos: i128) -> (u8, u8, u8, u32) {
    let hour = nanos / NANOS_PER_HOUR;
    let nanos = nanos - hour * NANOS_PER_HOUR;
    let minute = nanos / NANOS_PER_MINUTE;
    let nanos = nanos - minute * NANOS_PER_MINUTE;
    let second = nanos / NANOS_PER_SECOND;
    let nanosecond = nanos - second * NANOS_PER_SECOND;
    (hour as u8, minute as u8, second as u8, nanosecond as u32)
}

pub(crate) fn day_number_from_date(
    calendar: CfCalendar,
    year: i32,
    month: u8,
    day: u8,
) -> Result<i128> {
    validate_date(calendar, year, month, day)?;
    if calendar == CfCalendar::Standard {
        return Ok(standard_day_number(year, month, day));
    }
    Ok(days_before_year(calendar, year as i128)
        + days_before_month(calendar, year as i128, month)
        + i128::from(day - 1))
}

fn date_from_day_number(calendar: CfCalendar, day_number: i128) -> Result<(i32, u8, u8)> {
    match calendar {
        CfCalendar::NoLeap => fixed_year_date(calendar, day_number, 365),
        CfCalendar::AllLeap => fixed_year_date(calendar, day_number, 366),
        CfCalendar::Day360 => day360_date(day_number),
        CfCalendar::Julian => julian_date(day_number),
        CfCalendar::Standard => standard_date(day_number),
        CfCalendar::ProlepticGregorian => gregorian_date(day_number),
        CfCalendar::None => Err(Error::InvalidData(
            "cannot decode calendar date-times for CF calendar 'none'".into(),
        )),
    }
}

fn fixed_year_date(
    calendar: CfCalendar,
    day_number: i128,
    days_per_year: i128,
) -> Result<(i32, u8, u8)> {
    let year = floor_div(day_number, days_per_year);
    let day_of_year = day_number - year * days_per_year;
    date_from_year_day(calendar, year, day_of_year)
}

fn day360_date(day_number: i128) -> Result<(i32, u8, u8)> {
    let year = floor_div(day_number, 360);
    let day_of_year = day_number - year * 360;
    let month = day_of_year / 30 + 1;
    let day = day_of_year % 30 + 1;
    Ok((
        checked_i32(year, "CF 360_day year")?,
        month as u8,
        day as u8,
    ))
}

fn julian_date(day_number: i128) -> Result<(i32, u8, u8)> {
    let cycle = floor_div(day_number, 1_461);
    let mut day_in_cycle = day_number - cycle * 1_461;
    let mut year = cycle * 4;

    let day_of_year = if day_in_cycle < 366 {
        day_in_cycle
    } else {
        day_in_cycle -= 366;
        year += 1 + day_in_cycle / 365;
        day_in_cycle % 365
    };

    date_from_year_day(CfCalendar::Julian, year, day_of_year)
}

fn gregorian_date(day_number: i128) -> Result<(i32, u8, u8)> {
    let cycle = floor_div(day_number, 146_097);
    let day_in_cycle = day_number - cycle * 146_097;
    let mut lo = 0i128;
    let mut hi = 400i128;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if days_before_gregorian_year(mid) <= day_in_cycle {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let year = cycle * 400 + lo;
    let day_of_year = day_in_cycle - days_before_gregorian_year(lo);
    date_from_year_day(CfCalendar::ProlepticGregorian, year, day_of_year)
}

fn standard_date(day_number: i128) -> Result<(i32, u8, u8)> {
    let reform_start = julian_day_number_raw(
        STANDARD_LAST_JULIAN.0,
        STANDARD_LAST_JULIAN.1,
        STANDARD_LAST_JULIAN.2,
    ) + 1;

    if day_number < reform_start {
        julian_date(day_number)
    } else {
        gregorian_date(day_number - standard_gregorian_offset())
    }
}

fn date_from_year_day(
    calendar: CfCalendar,
    year: i128,
    mut day_of_year: i128,
) -> Result<(i32, u8, u8)> {
    let year_i32 = checked_i32(year, "CF decoded year")?;
    for month in 1..=12 {
        let month_len = i128::from(month_length(calendar, year, month));
        if day_of_year < month_len {
            return Ok((year_i32, month, (day_of_year + 1) as u8));
        }
        day_of_year -= month_len;
    }

    Err(Error::InvalidData(format!(
        "CF day-of-year {} is invalid for {:?} year {}",
        day_of_year, calendar, year
    )))
}

fn days_before_year(calendar: CfCalendar, year: i128) -> i128 {
    match calendar {
        CfCalendar::NoLeap => year * 365,
        CfCalendar::AllLeap => year * 366,
        CfCalendar::Day360 => year * 360,
        CfCalendar::Julian => year * 365 + floor_div(year + 3, 4),
        CfCalendar::Standard | CfCalendar::ProlepticGregorian | CfCalendar::None => {
            days_before_gregorian_year(year)
        }
    }
}

fn days_before_gregorian_year(year: i128) -> i128 {
    year * 365 + floor_div(year + 3, 4) - floor_div(year + 99, 100) + floor_div(year + 399, 400)
}

fn days_before_month(calendar: CfCalendar, year: i128, month: u8) -> i128 {
    (1..month)
        .map(|candidate| i128::from(month_length(calendar, year, candidate)))
        .sum()
}

fn standard_day_number(year: i32, month: u8, day: u8) -> i128 {
    if compare_ymd((year, month, day), STANDARD_LAST_JULIAN).is_le() {
        julian_day_number_raw(year, month, day)
    } else {
        gregorian_day_number_raw(year, month, day) + standard_gregorian_offset()
    }
}

fn standard_gregorian_offset() -> i128 {
    julian_day_number_raw(
        STANDARD_LAST_JULIAN.0,
        STANDARD_LAST_JULIAN.1,
        STANDARD_LAST_JULIAN.2,
    ) + 1
        - gregorian_day_number_raw(
            STANDARD_FIRST_GREGORIAN.0,
            STANDARD_FIRST_GREGORIAN.1,
            STANDARD_FIRST_GREGORIAN.2,
        )
}

fn julian_day_number_raw(year: i32, month: u8, day: u8) -> i128 {
    days_before_year(CfCalendar::Julian, year as i128)
        + days_before_month(CfCalendar::Julian, year as i128, month)
        + i128::from(day - 1)
}

fn gregorian_day_number_raw(year: i32, month: u8, day: u8) -> i128 {
    days_before_year(CfCalendar::ProlepticGregorian, year as i128)
        + days_before_month(CfCalendar::ProlepticGregorian, year as i128, month)
        + i128::from(day - 1)
}

fn month_length(calendar: CfCalendar, year: i128, month: u8) -> u8 {
    let index = usize::from(month - 1);
    match calendar {
        CfCalendar::NoLeap => COMMON_MONTH_LENGTHS[index],
        CfCalendar::AllLeap => LEAP_MONTH_LENGTHS[index],
        CfCalendar::Day360 => DAY360_MONTH_LENGTHS[index],
        CfCalendar::Julian => {
            if is_julian_leap_year(year) {
                LEAP_MONTH_LENGTHS[index]
            } else {
                COMMON_MONTH_LENGTHS[index]
            }
        }
        CfCalendar::Standard | CfCalendar::ProlepticGregorian | CfCalendar::None => {
            if is_gregorian_leap_year(year) {
                LEAP_MONTH_LENGTHS[index]
            } else {
                COMMON_MONTH_LENGTHS[index]
            }
        }
    }
}

fn is_julian_leap_year(year: i128) -> bool {
    year.rem_euclid(4) == 0
}

fn is_gregorian_leap_year(year: i128) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

fn checked_i32(value: i128, context: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::InvalidData(format!("{context} is out of range")))
}

pub(crate) fn compare_ymd(left: (i32, u8, u8), right: (i32, u8, u8)) -> std::cmp::Ordering {
    left.0
        .cmp(&right.0)
        .then_with(|| left.1.cmp(&right.1))
        .then_with(|| left.2.cmp(&right.2))
}

fn floor_div(numerator: i128, denominator: i128) -> i128 {
    debug_assert!(denominator > 0);
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType};

    fn attr(name: &str, value: &str) -> NcAttribute {
        NcAttribute {
            name: name.into(),
            value: NcAttrValue::Chars(value.into()),
        }
    }

    fn coordinate_var(name: &str, size: u64, attrs: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: name.into(),
            dimensions: vec![NcDimension {
                name: name.into(),
                size,
                is_unlimited: false,
            }],
            dtype: NcType::Double,
            attributes: attrs,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    fn dt(calendar: CfCalendar, date: (i32, u8, u8), time: (u8, u8, u8, u32)) -> CfDateTime {
        CfDateTime::new(
            calendar,
            CfDate::new(date.0, date.1, date.2),
            CfTimeOfDay::new(time.0, time.1, time.2, time.3).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn parse_days_since() {
        let tr = parse_time_units("days since 1970-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(tr.unit, CfTimeUnit::Days);
        assert_eq!(
            tr.epoch,
            dt(CfCalendar::Standard, (1970, 1, 1), (0, 0, 0, 0))
        );
    }

    #[test]
    fn parse_hours_since_with_time() {
        let tr = parse_time_units("hours since 2000-01-01 00:00:00", CfCalendar::Standard).unwrap();
        assert_eq!(tr.unit, CfTimeUnit::Hours);
        assert_eq!(
            tr.epoch,
            dt(CfCalendar::Standard, (2000, 1, 1), (0, 0, 0, 0))
        );
    }

    #[test]
    fn decode_days() {
        let tr = parse_time_units("days since 1970-01-01", CfCalendar::Standard).unwrap();
        let decoded = decode_time_exact(365.0, &tr).unwrap();
        assert_eq!(decoded.to_string(), "1971-01-01 00:00:00");
    }

    #[test]
    fn decode_hours() {
        let tr = parse_time_units("hours since 2000-01-01 00:00:00", CfCalendar::Standard).unwrap();
        let decoded = decode_time_exact(24.0, &tr).unwrap();
        assert_eq!(decoded.to_string(), "2000-01-02 00:00:00");
    }

    #[test]
    fn calendar_from_str() {
        assert_eq!(CfCalendar::parse("standard").unwrap(), CfCalendar::Standard);
        assert_eq!(CfCalendar::parse("noleap").unwrap(), CfCalendar::NoLeap);
        assert_eq!(CfCalendar::parse("365_day").unwrap(), CfCalendar::NoLeap);
        assert_eq!(CfCalendar::parse("360_day").unwrap(), CfCalendar::Day360);
        assert_eq!(
            CfCalendar::parse("proleptic_gregorian").unwrap(),
            CfCalendar::ProlepticGregorian
        );
    }

    #[test]
    fn calendar_parse_handles_none_and_rejects_unrecognized() {
        assert_eq!(CfCalendar::parse("none").unwrap(), CfCalendar::None);
        assert!(CfCalendar::parse("martian").is_err());
        let var = coordinate_var(
            "time",
            1,
            vec![
                attr("units", "days since 2000-01-01"),
                attr("calendar", "none"),
            ],
        );
        let time_ref = time_ref_from_variable(&var).unwrap().unwrap();
        assert_eq!(time_ref.calendar, CfCalendar::None);
        assert!(decode_time_exact(1.0, &time_ref).is_err());
    }

    #[test]
    fn parse_epoch_accepts_timezone_designators_and_iso_separator() {
        let cases = [
            (
                "seconds since 1980-01-06 00:00:00 UTC",
                dt(CfCalendar::Standard, (1980, 1, 6), (0, 0, 0, 0)),
            ),
            (
                "seconds since 1970-01-01T00:00:00Z",
                dt(CfCalendar::Standard, (1970, 1, 1), (0, 0, 0, 0)),
            ),
            (
                "hours since 1900-01-01 00:00:00.0 +00:00",
                dt(CfCalendar::Standard, (1900, 1, 1), (0, 0, 0, 0)),
            ),
            (
                "hours since 1900-01-01 00:00:00 +0000",
                dt(CfCalendar::Standard, (1900, 1, 1), (0, 0, 0, 0)),
            ),
            (
                "days since 2000-01-01 00:00:00 -5:00",
                dt(CfCalendar::Standard, (2000, 1, 1), (5, 0, 0, 0)),
            ),
            (
                "seconds since 2000-01-01 00:00:00 +05:30",
                dt(CfCalendar::Standard, (1999, 12, 31), (18, 30, 0, 0)),
            ),
            (
                "seconds since 2000-01-01 00:00:00.5Z",
                dt(CfCalendar::Standard, (2000, 1, 1), (0, 0, 0, 500_000_000)),
            ),
            (
                "seconds since 2000-01-01t00:00:00gmt",
                dt(CfCalendar::Standard, (2000, 1, 1), (0, 0, 0, 0)),
            ),
            (
                "seconds since 2000-01-01 00:00:00 +02",
                dt(CfCalendar::Standard, (1999, 12, 31), (22, 0, 0, 0)),
            ),
            (
                "seconds since 2000-01-01 00:00:00 -0530",
                dt(CfCalendar::Standard, (2000, 1, 1), (5, 30, 0, 0)),
            ),
        ];
        for (units, expected_epoch) in cases {
            let tr = parse_time_units(units, CfCalendar::Standard)
                .unwrap_or_else(|e| panic!("failed to parse '{units}': {e}"));
            assert_eq!(tr.epoch, expected_epoch, "units = {units}");
        }
        assert!(parse_time_units(
            "seconds since 2000-01-01 00:00:00 +99:00",
            CfCalendar::Standard
        )
        .is_err());
        assert!(parse_time_units(
            "seconds since 2000-01-01 00:00:00 FOO",
            CfCalendar::Standard
        )
        .is_err());
    }

    #[test]
    fn discover_time_coordinates_isolates_malformed_variable() {
        let bad = coordinate_var(
            "bad_time",
            3,
            vec![attr("units", "furlongs since yesterday")],
        );
        let good = coordinate_var(
            "time",
            3,
            vec![attr("units", "seconds since 1980-01-06 00:00:00 UTC")],
        );
        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![bad.dimensions()[0].clone(), good.dimensions()[0].clone()],
            variables: vec![bad, good],
            attributes: vec![],
            groups: vec![],
        };

        let coords = discover_time_coordinates(&group).unwrap();
        assert_eq!(coords.len(), 1);
        assert_eq!(coords[0].variable.name(), "time");

        let (coords, errors) = discover_time_coordinates_with_errors(&group);
        assert_eq!(coords.len(), 1);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].0, "bad_time");
    }

    #[test]
    fn invalid_units() {
        assert!(parse_time_units("invalid", CfCalendar::Standard).is_err());
        assert!(parse_time_units("furlongs since yesterday", CfCalendar::Standard).is_err());
    }

    #[test]
    fn standard_calendar_uses_gregorian_reform_transition() {
        let tr = parse_time_units("days since 1582-10-04", CfCalendar::Standard).unwrap();

        let exact = decode_time_exact(1.0, &tr).unwrap();
        assert_eq!(
            exact,
            dt(CfCalendar::Standard, (1582, 10, 15), (0, 0, 0, 0))
        );
        assert!(parse_time_units("days since 1582-10-10", CfCalendar::Standard).is_err());
    }

    #[test]
    fn parse_360_day_epoch_with_february_30() {
        let tr =
            parse_time_units("days since 2000-02-30 06:30:15.250", CfCalendar::Day360).unwrap();

        assert_eq!(
            tr.epoch,
            dt(CfCalendar::Day360, (2000, 2, 30), (6, 30, 15, 250_000_000))
        );
        assert!(parse_time_units("days since 2000-02-31", CfCalendar::Day360).is_err());
    }

    #[test]
    fn noleap_calendar_skips_february_29() {
        let tr = parse_time_units("days since 2000-01-01", CfCalendar::NoLeap).unwrap();

        let exact = decode_time_exact(59.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::NoLeap, (2000, 3, 1), (0, 0, 0, 0)));
    }

    #[test]
    fn all_leap_calendar_has_february_29_every_year() {
        let tr = parse_time_units("days since 2001-02-28", CfCalendar::AllLeap).unwrap();

        let exact = decode_time_exact(1.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::AllLeap, (2001, 2, 29), (0, 0, 0, 0)));
    }

    #[test]
    fn calendar_360_day_uses_uniform_30_day_months() {
        let tr = parse_time_units("hours since 2000-01-30 12:00:00", CfCalendar::Day360).unwrap();

        let exact = decode_time_exact(12.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::Day360, (2000, 2, 1), (0, 0, 0, 0)));

        let feb30 = parse_time_units("days since 2000-01-01", CfCalendar::Day360).unwrap();
        let exact = decode_time_exact(59.0, &feb30).unwrap();
        assert_eq!(exact, dt(CfCalendar::Day360, (2000, 2, 30), (0, 0, 0, 0)));
    }

    #[test]
    fn julian_calendar_leap_years_are_exact() {
        let tr = parse_time_units("days since 1900-02-28", CfCalendar::Julian).unwrap();

        let exact = decode_time_exact(1.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::Julian, (1900, 2, 29), (0, 0, 0, 0)));

        let exact = decode_time_exact(2.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::Julian, (1900, 3, 1), (0, 0, 0, 0)));
    }

    #[test]
    fn negative_offsets_use_calendar_arithmetic() {
        let tr = parse_time_units("days since 2001-01-01", CfCalendar::NoLeap).unwrap();

        let exact = decode_time_exact(-1.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::NoLeap, (2000, 12, 31), (0, 0, 0, 0)));
    }

    #[test]
    fn calendar_360_day_integer_month_offsets() {
        let tr = parse_time_units("months since 2000-01-30", CfCalendar::Day360).unwrap();

        let exact = decode_time_exact(1.0, &tr).unwrap();
        assert_eq!(exact, dt(CfCalendar::Day360, (2000, 2, 30), (0, 0, 0, 0)));

        let gregorian_months = parse_time_units(
            "calendar_months since 2000-01-30",
            CfCalendar::ProlepticGregorian,
        )
        .unwrap();
        // Integer month offsets are calendar-aware in every calendar.
        let exact = decode_time_exact(2.0, &gregorian_months).unwrap();
        assert_eq!(
            exact,
            dt(CfCalendar::ProlepticGregorian, (2000, 3, 30), (0, 0, 0, 0))
        );
        let landing_on_short_month = parse_time_units(
            "calendar_months since 2000-01-31",
            CfCalendar::ProlepticGregorian,
        )
        .unwrap();
        assert!(decode_time_exact(1.0, &landing_on_short_month).is_err());
        // Fractional months are exact only in 360_day.
        assert!(decode_time_exact(0.5, &gregorian_months).is_err());
        // Bare `months` is rejected outside `360_day`.
        let err = parse_time_units("months since 2000-01-30", CfCalendar::Standard).unwrap_err();
        assert!(err.to_string().contains("calendar_months"));
        let half = decode_time_exact(0.5, &tr).unwrap();
        assert_eq!(half, dt(CfCalendar::Day360, (2000, 2, 15), (0, 0, 0, 0)));
    }

    #[test]
    fn time_reference_from_variable_uses_units_and_calendar() {
        let var = coordinate_var(
            "time",
            3,
            vec![
                attr("units", "hours since 2001-01-01 12:00:00"),
                attr("calendar", "proleptic_gregorian"),
            ],
        );

        let time_ref = time_ref_from_variable(&var).unwrap().unwrap();
        assert_eq!(time_ref.unit, CfTimeUnit::Hours);
        assert_eq!(time_ref.calendar, CfCalendar::ProlepticGregorian);
        assert_eq!(
            time_ref.epoch,
            dt(CfCalendar::ProlepticGregorian, (2001, 1, 1), (12, 0, 0, 0))
        );
    }

    #[test]
    fn discover_time_coordinates_finds_non_coord_one_dim_variables() {
        let time = coordinate_var("time", 3, vec![attr("units", "days since 1970-01-01")]);
        let xtime = NcVariable {
            name: "XTIME".into(),
            dimensions: vec![NcDimension {
                name: "Time".into(),
                size: 3,
                is_unlimited: false,
            }],
            dtype: NcType::Double,
            attributes: vec![attr("units", "minutes since 2000-01-24 00:00:00")],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let two_d = NcVariable {
            name: "grid_time".into(),
            dimensions: vec![
                NcDimension {
                    name: "x".into(),
                    size: 2,
                    is_unlimited: false,
                },
                NcDimension {
                    name: "y".into(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Double,
            attributes: vec![attr("units", "days since 1970-01-01")],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![time.dimensions()[0].clone(), xtime.dimensions()[0].clone()],
            variables: vec![xtime, time, two_d],
            attributes: vec![],
            groups: vec![],
        };

        let times = discover_time_coordinates(&group).unwrap();
        let names: Vec<&str> = times.iter().map(|c| c.variable.name()).collect();
        assert_eq!(names, vec!["XTIME", "time"]);
    }

    #[test]
    fn discovers_variable_time_coordinate() {
        let time = coordinate_var("time", 3, vec![attr("units", "hours since 2000-01-01")]);
        let lat = coordinate_var("lat", 2, vec![attr("units", "degrees_north")]);
        let temperature = NcVariable {
            name: "temperature".into(),
            dimensions: vec![time.dimensions()[0].clone(), lat.dimensions()[0].clone()],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![time.dimensions()[0].clone(), lat.dimensions()[0].clone()],
            variables: vec![lat, time, temperature.clone()],
            attributes: vec![],
            groups: vec![],
        };

        let discovered = discover_variable_time_coordinate(&temperature, &group)
            .unwrap()
            .unwrap();
        assert_eq!(discovered.variable.name(), "time");
        assert_eq!(discovered.time_ref.unit, CfTimeUnit::Hours);
    }

    #[test]
    fn time_coordinate_values_decode_from_units() {
        let var = coordinate_var("time", 2, vec![attr("units", "days since 1970-01-01")]);

        let decoded = decode_time_coordinate_values_exact(&var, &[0.0, 1.0])
            .unwrap()
            .unwrap();
        assert_eq!(decoded[0].to_string(), "1970-01-01 00:00:00");
        assert_eq!(decoded[1].to_string(), "1970-01-02 00:00:00");
    }

    #[test]
    fn sub_second_units_decode_exactly() {
        let ms = parse_time_units("milliseconds since 2000-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(ms.unit, CfTimeUnit::Milliseconds);
        let d = decode_time_exact(1500.0, &ms).unwrap();
        assert_eq!(d.to_string(), "2000-01-01 00:00:01.500000000");

        let us = parse_time_units("microseconds since 2000-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(us.unit, CfTimeUnit::Microseconds);
        let d = decode_time_exact(1.0, &us).unwrap();
        assert_eq!(d.nanosecond, 1_000);

        let ns = parse_time_units("ns since 2000-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(ns.unit, CfTimeUnit::Nanoseconds);
        let d = decode_time_exact(7.0, &ns).unwrap();
        assert_eq!(d.nanosecond, 7);
    }

    #[test]
    fn years_units_are_calendar_aware() {
        let tr = parse_time_units("calendar_years since 2000-02-29", CfCalendar::Standard).unwrap();
        assert_eq!(tr.unit, CfTimeUnit::CalendarYears);
        let d = decode_time_exact(4.0, &tr).unwrap();
        assert_eq!(d, dt(CfCalendar::Standard, (2004, 2, 29), (0, 0, 0, 0)));
        assert!(decode_time_exact(1.0, &tr).is_err());
        assert!(decode_time_exact(0.5, &tr).is_err());
        assert!(parse_time_units("years since 2000-02-29", CfCalendar::Standard).is_err());

        let common =
            parse_time_units("common_years since 2000-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(common.unit, CfTimeUnit::CommonYears);
        assert_eq!(
            decode_time_exact(1.0, &common).unwrap(),
            dt(CfCalendar::Standard, (2000, 12, 31), (0, 0, 0, 0))
        );

        let leap = parse_time_units("leap_years since 2001-01-01", CfCalendar::Standard).unwrap();
        assert_eq!(leap.unit, CfTimeUnit::LeapYears);
        assert_eq!(
            decode_time_exact(1.0, &leap).unwrap(),
            dt(CfCalendar::Standard, (2002, 1, 2), (0, 0, 0, 0))
        );

        let d360 = parse_time_units("years since 2000-01-01", CfCalendar::Day360).unwrap();
        let d = decode_time_exact(0.5, &d360).unwrap();
        assert_eq!(d, dt(CfCalendar::Day360, (2000, 7, 1), (0, 0, 0, 0)));
    }

    #[test]
    fn non_ascii_units_do_not_panic() {
        // U+212A KELVIN SIGN lowercases to ASCII 'k' with a different UTF-8 length.
        assert!(parse_time_units("\u{212A} since 2000-01-01", CfCalendar::Standard).is_err());
        assert!(parse_time_units(
            "\u{130}\u{130}\u{130} since 2000-01-01",
            CfCalendar::Standard
        )
        .is_err());
        let var = coordinate_var(
            "time",
            1,
            vec![attr("units", "\u{212A}\u{212A} since 2000-01-01")],
        );
        assert!(time_ref_from_variable(&var).is_err());
    }

    #[test]
    fn large_offsets_preserve_exact_nanoseconds() {
        let secs =
            parse_time_units("seconds since 2000-01-01 00:00:00", CfCalendar::Standard).unwrap();
        let exact = decode_time_exact(1_000_000_000.125, &secs).unwrap();
        assert_eq!(
            exact,
            dt(CfCalendar::Standard, (2031, 9, 9), (1, 46, 40, 125_000_000))
        );

        let neg = decode_time_exact(-1_000_000_000.125, &secs).unwrap();
        assert_eq!(
            neg,
            dt(
                CfCalendar::Standard,
                (1968, 4, 23),
                (22, 13, 19, 875_000_000)
            )
        );

        let days = parse_time_units(
            "days since 0001-01-01 00:00:00",
            CfCalendar::ProlepticGregorian,
        )
        .unwrap();
        let day_exact = decode_time_exact(738_000.5, &days).unwrap();
        assert_eq!(
            day_exact,
            dt(CfCalendar::ProlepticGregorian, (2021, 7, 30), (12, 0, 0, 0))
        );

        let day360_yr = parse_time_units("years since 0001-01-01", CfCalendar::Day360).unwrap();
        let y_exact = decode_time_exact(2_000.25, &day360_yr).unwrap();
        assert_eq!(y_exact, dt(CfCalendar::Day360, (2001, 4, 1), (0, 0, 0, 0)));
    }
}
