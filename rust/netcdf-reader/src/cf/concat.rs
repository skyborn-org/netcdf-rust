//! Multi-file CF time-coordinate rebasing and sequence diagnostics (CF §4.4, §7.1).
//!
//! Converts heterogeneous time units and reference epochs (e.g. `days since 1850-01-01`,
//! `hours since 1900-01-01`, `seconds since 2000-01-01`, and sub-second units) onto a
//! single target unit and epoch using exact `i128` nanosecond arithmetic, keeping linked
//! `bounds` / `climatology` arrays in lockstep and checking calendars, dtype
//! representability, duplicates, overlaps, gaps, and non-monotonic ordering.

use std::cmp::Ordering;

use crate::error::{Error, Result};
use crate::types::{NcType, NcVariable};
use crate::NcFile;

use super::time::{
    add_nanoseconds, compare_ymd, day_number_from_date, fixed_unit_nanos, parse_time_units,
    parse_variable_calendar, scaled_value_to_nanos, CfCalendar, CfDateTime, CfTimeRef, CfTimeUnit,
    NANOS_PER_DAY, NANOS_PER_HOUR, NANOS_PER_MINUTE, NANOS_PER_SECOND, STANDARD_FIRST_GREGORIAN,
};
use super::{read_raw_integer_array, resolve_var_path_in_tree};

/// Exact typed storage for numeric CF time coordinates and linked bounds.
#[derive(Debug, Clone, PartialEq)]
pub enum TimeCoordinateValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl TimeCoordinateValues {
    pub fn len(&self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> TargetTimeDtype {
        match self {
            Self::I32(_) => TargetTimeDtype::I32,
            Self::I64(_) => TargetTimeDtype::I64,
            Self::F32(_) => TargetTimeDtype::F32,
            Self::F64(_) => TargetTimeDtype::F64,
        }
    }
}

/// Flattened CF `bounds` or `climatology` values linked to a time coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeBoundsValues {
    pub variable_name: String,
    pub values: TimeCoordinateValues,
    /// Trailing vertex dimension length (typically `2` for CF §7.1 cell bounds).
    pub width: usize,
    pub is_climatology: bool,
}

/// One file's time coordinate metadata, values, and optional lockstep bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeSliceInput {
    pub units: String,
    pub calendar: CfCalendar,
    pub values: TimeCoordinateValues,
    pub bounds: Option<TimeBoundsValues>,
}

/// Target numeric dtype for rebased time values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetTimeDtype {
    I32,
    I64,
    F32,
    F64,
}

/// Policy when concatenating inputs whose CF `calendar` attributes differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalendarMismatchPolicy {
    /// Reject any calendar mismatch with a typed error (default).
    #[default]
    Reject,
    /// Permit mixing `standard` and `proleptic_gregorian` when every epoch and
    /// timestamp lies on or after the Gregorian reform date (1582-10-15).
    AllowStandardProlepticPostReform,
    /// Explicitly reinterpret all inputs as using the target calendar.
    ReinterpretAsTarget,
}

/// Policy when target dtype cannot represent a rebased value without overflow or precision loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DtypePromotionPolicy {
    /// Fail deterministically on overflow, truncation, or precision loss (default).
    #[default]
    Strict,
    /// Promote `i32 -> i64` or `f32 -> f64` when needed to keep rebasing exact.
    PromoteIfNeeded,
}

/// Target unit selection rule for [`plan_time_rebase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetTimeUnit {
    /// Use the first input's time unit (default).
    #[default]
    First,
    /// Use the finest unit across all inputs (e.g. `seconds` over `hours` and `days`).
    Finest,
    /// Use an explicit CF time unit.
    Explicit(CfTimeUnit),
}

/// Configuration for multi-file time rebasing and sequence validation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TimeRebaseOptions {
    pub target_unit: TargetTimeUnit,
    pub target_epoch: Option<CfDateTime>,
    pub target_calendar: Option<CfCalendar>,
    pub target_dtype: Option<TargetTimeDtype>,
    pub calendar_policy: CalendarMismatchPolicy,
    pub promotion_policy: DtypePromotionPolicy,
    /// Optional expected step between consecutive timestamps (in nanoseconds) for gap detection.
    pub expected_step_nanos: Option<i128>,
}

/// Ordering or cadence diagnostic across concatenated input slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimeSequenceDiagnostic {
    Duplicate {
        prev_file: usize,
        prev_index: usize,
        file: usize,
        index: usize,
        offset_nanos: i128,
    },
    Overlap {
        prev_file: usize,
        prev_end_index: usize,
        file: usize,
        start_index: usize,
        prev_end_nanos: i128,
        start_nanos: i128,
    },
    NonMonotonic {
        prev_file: usize,
        prev_index: usize,
        file: usize,
        index: usize,
        prev_nanos: i128,
        curr_nanos: i128,
    },
    Gap {
        prev_file: usize,
        prev_index: usize,
        file: usize,
        index: usize,
        delta_nanos: i128,
        expected_step_nanos: i128,
    },
}

/// Rebased values for one input file slice.
#[derive(Debug, Clone, PartialEq)]
pub struct RebasedTimeSlice {
    pub file_index: usize,
    pub source_units: String,
    pub source_calendar: CfCalendar,
    pub epoch_delta_nanos: i128,
    pub values: TimeCoordinateValues,
    pub bounds: Option<TimeBoundsValues>,
}

/// Complete multi-file time rebasing plan and exact nanosecond diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeRebasePlan {
    pub target_ref: CfTimeRef,
    pub target_dtype: TargetTimeDtype,
    pub promoted_dtype: bool,
    pub slices: Vec<RebasedTimeSlice>,
    pub diagnostics: Vec<TimeSequenceDiagnostic>,
}

impl TimeRebasePlan {
    /// Format the unified CF `units` attribute string (e.g. `"days since 1850-01-01 00:00:00"`).
    pub fn target_units_string(&self) -> String {
        format!(
            "{} since {}",
            unit_label(self.target_ref.unit),
            self.target_ref.epoch
        )
    }

    /// Concatenate all rebased coordinate values across files in order.
    pub fn concatenated_values(&self) -> TimeCoordinateValues {
        concat_values(self.slices.iter().map(|s| &s.values), self.target_dtype)
    }

    /// Concatenate all rebased bounds values if every slice carries bounds.
    pub fn concatenated_bounds(&self) -> Option<TimeBoundsValues> {
        let first = self.slices.first()?.bounds.as_ref()?;
        if !self.slices.iter().all(|s| {
            s.bounds
                .as_ref()
                .is_some_and(|b| b.width == first.width && b.is_climatology == first.is_climatology)
        }) {
            return None;
        }
        let values = concat_values(
            self.slices
                .iter()
                .filter_map(|s| s.bounds.as_ref().map(|b| &b.values)),
            self.target_dtype,
        );
        Some(TimeBoundsValues {
            variable_name: first.variable_name.clone(),
            values,
            width: first.width,
            is_climatology: first.is_climatology,
        })
    }
}

fn unit_label(unit: CfTimeUnit) -> &'static str {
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

fn unit_nanos_for_calendar(unit: CfTimeUnit, calendar: CfCalendar) -> Result<i128> {
    if calendar == CfCalendar::Day360 {
        match unit {
            CfTimeUnit::Months => return Ok(30 * NANOS_PER_DAY),
            CfTimeUnit::Years => return Ok(360 * NANOS_PER_DAY),
            _ => {}
        }
    }
    fixed_unit_nanos(unit)
}

fn datetime_nanos_of_day(dt: CfDateTime) -> i128 {
    i128::from(dt.hour) * NANOS_PER_HOUR
        + i128::from(dt.minute) * NANOS_PER_MINUTE
        + i128::from(dt.second) * NANOS_PER_SECOND
        + i128::from(dt.nanosecond)
}

/// Exact signed nanosecond difference `lhs - rhs` using `calendar` day numbering.
fn datetime_diff_nanos(lhs: CfDateTime, rhs: CfDateTime, calendar: CfCalendar) -> Result<i128> {
    let day_lhs = day_number_from_date(calendar, lhs.year, lhs.month, lhs.day)?;
    let day_rhs = day_number_from_date(calendar, rhs.year, rhs.month, rhs.day)?;
    let day_diff = day_lhs
        .checked_sub(day_rhs)
        .ok_or_else(|| Error::InvalidData("epoch day difference overflows i128".into()))?;
    let tod_diff = datetime_nanos_of_day(lhs) - datetime_nanos_of_day(rhs);
    day_diff
        .checked_mul(NANOS_PER_DAY)
        .and_then(|d| d.checked_add(tod_diff))
        .ok_or_else(|| Error::InvalidData("epoch nanosecond difference overflows i128".into()))
}

fn is_post_reform(dt: CfDateTime) -> bool {
    compare_ymd((dt.year, dt.month, dt.day), STANDARD_FIRST_GREGORIAN).is_ge()
}

fn is_gregorian_family(cal: CfCalendar) -> bool {
    matches!(cal, CfCalendar::Standard | CfCalendar::ProlepticGregorian)
}

fn scale_int_slice<T: Copy + Into<i128>>(
    values: &[T],
    src_scale: i128,
    epoch_delta_nanos: i128,
    label: &str,
) -> Result<Vec<i128>> {
    values
        .iter()
        .map(|&v| {
            v.into()
                .checked_mul(src_scale)
                .and_then(|d| d.checked_add(epoch_delta_nanos))
                .ok_or_else(|| Error::InvalidData(format!("{label} overflows i128")))
        })
        .collect()
}

fn scale_float_slice<T: Copy + Into<f64>>(
    values: &[T],
    src_scale: i128,
    epoch_delta_nanos: i128,
    label: &str,
) -> Result<Vec<i128>> {
    values
        .iter()
        .map(|&v| {
            scaled_value_to_nanos(v.into(), src_scale, label)?
                .checked_add(epoch_delta_nanos)
                .ok_or_else(|| Error::InvalidData(format!("{label} overflows i128")))
        })
        .collect()
}

fn values_to_nanos_offsets(
    values: &TimeCoordinateValues,
    src_scale: i128,
    epoch_delta_nanos: i128,
    label: &str,
) -> Result<Vec<i128>> {
    match values {
        TimeCoordinateValues::I32(vs) => scale_int_slice(vs, src_scale, epoch_delta_nanos, label),
        TimeCoordinateValues::I64(vs) => scale_int_slice(vs, src_scale, epoch_delta_nanos, label),
        TimeCoordinateValues::F32(vs) => scale_float_slice(vs, src_scale, epoch_delta_nanos, label),
        TimeCoordinateValues::F64(vs) => scale_float_slice(vs, src_scale, epoch_delta_nanos, label),
    }
}

fn nanos_to_int_vec<T: TryFrom<i128>>(
    offsets_nanos: &[i128],
    dst_scale: i128,
    overflow_hint: &str,
) -> Result<Vec<T>> {
    offsets_nanos
        .iter()
        .map(|&ns| {
            if ns % dst_scale != 0 {
                return Err(Error::InvalidData(format!(
                    "time offset {ns} ns is not exactly divisible by target unit scale {dst_scale} ns"
                )));
            }
            let q = ns / dst_scale;
            T::try_from(q).map_err(|_| Error::InvalidData(format!("rebased time value {q} {overflow_hint}")))
        })
        .collect()
}

#[inline]
fn nanos_to_f64(ns: i128, dst_scale: i128) -> f64 {
    (ns / dst_scale) as f64 + ((ns % dst_scale) as f64 / dst_scale as f64)
}

fn nanos_to_target_values(
    offsets_nanos: &[i128],
    dst_scale: i128,
    dtype: TargetTimeDtype,
) -> Result<TimeCoordinateValues> {
    match dtype {
        TargetTimeDtype::I32 => Ok(TimeCoordinateValues::I32(nanos_to_int_vec(
            offsets_nanos,
            dst_scale,
            "overflows i32; enable DtypePromotionPolicy::PromoteIfNeeded",
        )?)),
        TargetTimeDtype::I64 => Ok(TimeCoordinateValues::I64(nanos_to_int_vec(
            offsets_nanos,
            dst_scale,
            "overflows i64",
        )?)),
        TargetTimeDtype::F32 => {
            let mut out = Vec::with_capacity(offsets_nanos.len());
            for &ns in offsets_nanos {
                let val_f64 = nanos_to_f64(ns, dst_scale);
                let val_f32 = val_f64 as f32;
                if !val_f32.is_finite() {
                    return Err(Error::InvalidData(format!(
                        "rebased time value {val_f64} overflows f32; enable DtypePromotionPolicy::PromoteIfNeeded"
                    )));
                }
                let roundtrip = scaled_value_to_nanos(
                    f64::from(val_f32),
                    dst_scale,
                    "rebased f32 roundtrip check",
                )?;
                if roundtrip != ns {
                    return Err(Error::InvalidData(format!(
                        "rebased time value {val_f64} loses precision in f32 ({ns} ns -> {roundtrip} ns); enable DtypePromotionPolicy::PromoteIfNeeded"
                    )));
                }
                out.push(val_f32);
            }
            Ok(TimeCoordinateValues::F32(out))
        }
        TargetTimeDtype::F64 => Ok(TimeCoordinateValues::F64(
            offsets_nanos
                .iter()
                .map(|&ns| nanos_to_f64(ns, dst_scale))
                .collect(),
        )),
    }
}

fn concat_values<'a>(
    parts: impl Iterator<Item = &'a TimeCoordinateValues>,
    dtype: TargetTimeDtype,
) -> TimeCoordinateValues {
    macro_rules! collect_variant {
        ($variant:ident) => {{
            let mut out = Vec::new();
            for part in parts {
                if let TimeCoordinateValues::$variant(vs) = part {
                    out.extend_from_slice(vs);
                }
            }
            TimeCoordinateValues::$variant(out)
        }};
    }
    match dtype {
        TargetTimeDtype::I32 => collect_variant!(I32),
        TargetTimeDtype::I64 => collect_variant!(I64),
        TargetTimeDtype::F32 => collect_variant!(F32),
        TargetTimeDtype::F64 => collect_variant!(F64),
    }
}

fn promoted_dtype_for(dtype: TargetTimeDtype) -> Option<TargetTimeDtype> {
    match dtype {
        TargetTimeDtype::I32 => Some(TargetTimeDtype::I64),
        TargetTimeDtype::F32 => Some(TargetTimeDtype::F64),
        TargetTimeDtype::I64 | TargetTimeDtype::F64 => None,
    }
}

fn choose_initial_dtype(
    inputs: &[TimeSliceInput],
    explicit: Option<TargetTimeDtype>,
) -> TargetTimeDtype {
    if let Some(dtype) = explicit {
        return dtype;
    }
    let mut has_i64 = false;
    let mut has_f32 = false;
    let mut has_f64 = false;
    for inp in inputs {
        let mut observe = |dt: TargetTimeDtype| match dt {
            TargetTimeDtype::I32 => {}
            TargetTimeDtype::I64 => has_i64 = true,
            TargetTimeDtype::F32 => has_f32 = true,
            TargetTimeDtype::F64 => has_f64 = true,
        };
        observe(inp.values.dtype());
        if let Some(bounds) = &inp.bounds {
            observe(bounds.values.dtype());
        }
    }
    if has_f64 || (has_f32 && has_i64) {
        TargetTimeDtype::F64
    } else if has_f32 {
        TargetTimeDtype::F32
    } else if has_i64 {
        TargetTimeDtype::I64
    } else {
        TargetTimeDtype::I32
    }
}

fn choose_target_unit(
    refs: &[CfTimeRef],
    calendar: CfCalendar,
    policy: TargetTimeUnit,
) -> Result<CfTimeUnit> {
    match policy {
        TargetTimeUnit::First => Ok(refs[0].unit),
        TargetTimeUnit::Explicit(u) => {
            unit_nanos_for_calendar(u, calendar)?;
            Ok(u)
        }
        TargetTimeUnit::Finest => {
            let mut best = refs[0].unit;
            let mut best_scale = unit_nanos_for_calendar(best, calendar)?;
            for tr in &refs[1..] {
                let scale = unit_nanos_for_calendar(tr.unit, calendar)?;
                if scale < best_scale {
                    best = tr.unit;
                    best_scale = scale;
                }
            }
            Ok(best)
        }
    }
}

fn resolve_target_calendar(
    inputs: &[TimeSliceInput],
    options: &TimeRebaseOptions,
) -> Result<(CfCalendar, bool)> {
    let target_cal = options.target_calendar.unwrap_or(inputs[0].calendar);
    if target_cal == CfCalendar::None {
        return Err(Error::InvalidData(
            "cannot rebase time coordinates using CF calendar 'none'".into(),
        ));
    }
    let mut use_proleptic_for_diff = false;
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.calendar == CfCalendar::None {
            return Err(Error::InvalidData(format!(
                "file {idx} uses CF calendar 'none', which cannot be rebased"
            )));
        }
        if inp.calendar == target_cal {
            continue;
        }
        match options.calendar_policy {
            CalendarMismatchPolicy::Reject => {
                return Err(Error::InvalidData(format!(
                    "calendar mismatch at file {idx}: got {:?}, expected {:?}",
                    inp.calendar, target_cal
                )));
            }
            CalendarMismatchPolicy::AllowStandardProlepticPostReform => {
                if !is_gregorian_family(inp.calendar) || !is_gregorian_family(target_cal) {
                    return Err(Error::InvalidData(format!(
                        "incompatible calendars at file {idx}: {:?} vs {:?}",
                        inp.calendar, target_cal
                    )));
                }
                use_proleptic_for_diff = true;
            }
            CalendarMismatchPolicy::ReinterpretAsTarget => {}
        }
    }
    Ok((target_cal, use_proleptic_for_diff))
}

fn collect_diagnostics(
    per_file_nanos: &[Vec<i128>],
    expected_step_nanos: Option<i128>,
) -> Vec<TimeSequenceDiagnostic> {
    let mut diags = Vec::new();
    let mut prev: Option<(usize, usize, i128)> = None;

    for (file_idx, offsets) in per_file_nanos.iter().enumerate() {
        if let (Some((prev_file, prev_end_idx, prev_end_ns)), Some(&start_ns)) =
            (prev, offsets.first())
        {
            if file_idx > prev_file && start_ns < prev_end_ns {
                diags.push(TimeSequenceDiagnostic::Overlap {
                    prev_file,
                    prev_end_index: prev_end_idx,
                    file: file_idx,
                    start_index: 0,
                    prev_end_nanos: prev_end_ns,
                    start_nanos: start_ns,
                });
            }
        }
        for (idx, &curr_ns) in offsets.iter().enumerate() {
            if let Some((prev_file, prev_index, prev_ns)) = prev {
                match curr_ns.cmp(&prev_ns) {
                    Ordering::Equal => diags.push(TimeSequenceDiagnostic::Duplicate {
                        prev_file,
                        prev_index,
                        file: file_idx,
                        index: idx,
                        offset_nanos: curr_ns,
                    }),
                    Ordering::Less => diags.push(TimeSequenceDiagnostic::NonMonotonic {
                        prev_file,
                        prev_index,
                        file: file_idx,
                        index: idx,
                        prev_nanos: prev_ns,
                        curr_nanos: curr_ns,
                    }),
                    Ordering::Greater => {
                        if let Some(step) = expected_step_nanos {
                            let delta = curr_ns.saturating_sub(prev_ns);
                            if delta > step {
                                diags.push(TimeSequenceDiagnostic::Gap {
                                    prev_file,
                                    prev_index,
                                    file: file_idx,
                                    index: idx,
                                    delta_nanos: delta,
                                    expected_step_nanos: step,
                                });
                            }
                        }
                    }
                }
            }
            prev = Some((file_idx, idx, curr_ns));
        }
    }
    diags
}

/// Convert a slice of numeric values from `src_units` to `dst_units` in exact `i128` nanoseconds.
pub fn rebase_time_values(
    src_units: &str,
    dst_units: &str,
    calendar: CfCalendar,
    values: &TimeCoordinateValues,
    promotion_policy: DtypePromotionPolicy,
) -> Result<(TimeCoordinateValues, bool)> {
    let input = TimeSliceInput {
        units: src_units.to_string(),
        calendar,
        values: values.clone(),
        bounds: None,
    };
    let dst_ref = parse_time_units(dst_units, calendar)?;
    let options = TimeRebaseOptions {
        target_unit: TargetTimeUnit::Explicit(dst_ref.unit),
        target_epoch: Some(dst_ref.epoch),
        target_calendar: Some(calendar),
        target_dtype: Some(values.dtype()),
        promotion_policy,
        ..TimeRebaseOptions::default()
    };
    let plan = plan_time_rebase(&[input], &options)?;
    let slice = plan
        .slices
        .into_iter()
        .next()
        .ok_or_else(|| Error::InvalidData("empty rebase plan".into()))?;
    Ok((slice.values, plan.promoted_dtype))
}

/// Plan and execute exact multi-file CF time-coordinate rebasing with lockstep bounds conversion.
pub fn plan_time_rebase(
    inputs: &[TimeSliceInput],
    options: &TimeRebaseOptions,
) -> Result<TimeRebasePlan> {
    if inputs.is_empty() {
        return Err(Error::InvalidData(
            "plan_time_rebase requires at least one input slice".into(),
        ));
    }

    let (target_calendar, use_proleptic_for_diff) = resolve_target_calendar(inputs, options)?;
    let mut parsed_refs = Vec::with_capacity(inputs.len());
    for (idx, inp) in inputs.iter().enumerate() {
        let tr = parse_time_units(&inp.units, inp.calendar)?;
        if let Some(bounds) = &inp.bounds {
            if bounds.width == 0 {
                return Err(Error::InvalidData(format!(
                    "file {idx} bounds '{}' has zero vertex width",
                    bounds.variable_name
                )));
            }
            let expected = inp
                .values
                .len()
                .checked_mul(bounds.width)
                .ok_or_else(|| Error::InvalidData("bounds element count overflow".into()))?;
            if bounds.values.len() != expected {
                return Err(Error::InvalidData(format!(
                    "file {idx} bounds '{}' has {} elements, expected {expected} ({} x {})",
                    bounds.variable_name,
                    bounds.values.len(),
                    inp.values.len(),
                    bounds.width
                )));
            }
        }
        parsed_refs.push(tr);
    }

    let target_unit = choose_target_unit(&parsed_refs, target_calendar, options.target_unit)?;
    let target_epoch = options.target_epoch.unwrap_or(parsed_refs[0].epoch);
    let target_scale = unit_nanos_for_calendar(target_unit, target_calendar)?;
    let diff_cal = if use_proleptic_for_diff {
        CfCalendar::ProlepticGregorian
    } else {
        target_calendar
    };

    if use_proleptic_for_diff && !is_post_reform(target_epoch) {
        return Err(Error::InvalidData(format!(
            "target epoch {target_epoch} precedes Gregorian reform 1582-10-15"
        )));
    }

    let mut per_file_nanos = Vec::with_capacity(inputs.len());
    let mut per_file_bounds_nanos = Vec::with_capacity(inputs.len());
    let mut epoch_deltas = Vec::with_capacity(inputs.len());

    for (idx, (inp, tr)) in inputs.iter().zip(parsed_refs.iter()).enumerate() {
        if use_proleptic_for_diff && !is_post_reform(tr.epoch) {
            return Err(Error::InvalidData(format!(
                "file {idx} epoch {} precedes Gregorian reform 1582-10-15",
                tr.epoch
            )));
        }
        let src_scale = unit_nanos_for_calendar(tr.unit, tr.calendar)?;
        let epoch_delta = datetime_diff_nanos(tr.epoch, target_epoch, diff_cal)?;
        let coord_ns = values_to_nanos_offsets(&inp.values, src_scale, epoch_delta, "CF time")?;
        let check_post_reform = |offsets: &[i128], kind: &str| -> Result<()> {
            if use_proleptic_for_diff {
                for &ns in offsets {
                    let dt = add_nanoseconds(target_epoch, ns)?;
                    if !is_post_reform(dt) {
                        return Err(Error::InvalidData(format!(
                            "file {idx} {kind} {dt} precedes Gregorian reform 1582-10-15"
                        )));
                    }
                }
            }
            Ok(())
        };
        check_post_reform(&coord_ns, "timestamp")?;
        let bounds_ns = match &inp.bounds {
            Some(bounds) => {
                let b_ns = values_to_nanos_offsets(
                    &bounds.values,
                    src_scale,
                    epoch_delta,
                    "CF time bounds",
                )?;
                check_post_reform(&b_ns, "bound")?;
                Some(b_ns)
            }
            None => None,
        };
        epoch_deltas.push(epoch_delta);
        per_file_nanos.push(coord_ns);
        per_file_bounds_nanos.push(bounds_ns);
    }

    let initial_dtype = choose_initial_dtype(inputs, options.target_dtype);
    let mut chosen_dtype = initial_dtype;
    let mut promoted = false;
    let converted_slices = loop {
        let mut attempt = Vec::with_capacity(inputs.len());
        let mut failed: Option<Error> = None;
        for (idx, inp) in inputs.iter().enumerate() {
            let coord_res =
                nanos_to_target_values(&per_file_nanos[idx], target_scale, chosen_dtype);
            let bounds_res = match (&inp.bounds, &per_file_bounds_nanos[idx]) {
                (Some(b), Some(b_ns)) => nanos_to_target_values(b_ns, target_scale, chosen_dtype)
                    .map(|values| {
                        Some(TimeBoundsValues {
                            variable_name: b.variable_name.clone(),
                            values,
                            width: b.width,
                            is_climatology: b.is_climatology,
                        })
                    }),
                _ => Ok(None),
            };
            match (coord_res, bounds_res) {
                (Ok(values), Ok(bounds)) => attempt.push(RebasedTimeSlice {
                    file_index: idx,
                    source_units: inp.units.clone(),
                    source_calendar: inp.calendar,
                    epoch_delta_nanos: epoch_deltas[idx],
                    values,
                    bounds,
                }),
                (Err(err), _) | (_, Err(err)) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        match failed {
            None => break attempt,
            Some(err) => {
                if options.promotion_policy == DtypePromotionPolicy::PromoteIfNeeded {
                    if let Some(next_dtype) = promoted_dtype_for(chosen_dtype) {
                        chosen_dtype = next_dtype;
                        promoted = true;
                        continue;
                    }
                }
                return Err(err);
            }
        }
    };

    let diagnostics = collect_diagnostics(&per_file_nanos, options.expected_step_nanos);
    Ok(TimeRebasePlan {
        target_ref: CfTimeRef {
            unit: target_unit,
            epoch: target_epoch,
            calendar: target_calendar,
        },
        target_dtype: chosen_dtype,
        promoted_dtype: promoted,
        slices: converted_slices,
        diagnostics,
    })
}

fn collect_raw_ints<T: TryFrom<i128>>(
    file: &NcFile,
    path: &str,
    type_name: &str,
) -> Result<Vec<T>> {
    let raw = read_raw_integer_array(file, path)?;
    (0..raw.len())
        .map(|i| {
            let v = raw.get_i128(i).ok_or_else(|| {
                Error::InvalidData(format!("missing integer element {i} in '{path}'"))
            })?;
            T::try_from(v).map_err(|_| {
                Error::InvalidData(format!(
                    "time integer {v} in '{path}' overflows {type_name}"
                ))
            })
        })
        .collect()
}

fn read_time_values_from_file(
    file: &NcFile,
    var: &NcVariable,
    path: &str,
) -> Result<TimeCoordinateValues> {
    match var.dtype {
        NcType::Byte | NcType::UByte | NcType::Short | NcType::UShort | NcType::Int => Ok(
            TimeCoordinateValues::I32(collect_raw_ints(file, path, "i32")?),
        ),
        NcType::UInt | NcType::Int64 | NcType::UInt64 => Ok(TimeCoordinateValues::I64(
            collect_raw_ints(file, path, "i64")?,
        )),
        NcType::Float => Ok(TimeCoordinateValues::F32(
            file.read_variable::<f32>(path)?.into_iter().collect(),
        )),
        NcType::Double => Ok(TimeCoordinateValues::F64(
            file.read_variable::<f64>(path)?.into_iter().collect(),
        )),
        ref other => Err(Error::TypeMismatch {
            expected: "numeric time coordinate".into(),
            actual: format!("{other:?}"),
        }),
    }
}

/// Read a CF time coordinate and any linked `bounds` / `climatology` variable from `file`.
pub fn read_time_slice_from_file(file: &NcFile, time_var_path: &str) -> Result<TimeSliceInput> {
    let var = file.variable(time_var_path)?;
    let units = var
        .attribute("units")
        .and_then(|a| a.value.as_string())
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "time variable '{time_var_path}' is missing a string 'units' attribute"
            ))
        })?;
    let calendar = parse_variable_calendar(var)?;
    let values = read_time_values_from_file(file, var, time_var_path)?;
    let root = file.root_group()?;

    let find_linked = |attr: &str| -> Option<(String, &NcVariable)> {
        let target = var
            .attribute(attr)
            .and_then(|a| a.value.as_string())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        resolve_var_path_in_tree(root, time_var_path, &target)
    };
    let (linked, is_climatology) = if let Some(b) = find_linked("bounds") {
        (Some(b), false)
    } else if let Some(c) = find_linked("climatology") {
        (Some(c), true)
    } else {
        (None, false)
    };

    let bounds = if let Some((bpath, bvar)) = linked {
        if bvar.ndim() != 2 {
            return Err(Error::InvalidData(format!(
                "time bounds variable '{}' must be 2-D, got rank {}",
                bvar.name,
                bvar.ndim()
            )));
        }
        let width =
            crate::types::checked_usize_from_u64(bvar.dimensions[1].size, "time bounds width")?;
        let bvalues = read_time_values_from_file(file, bvar, &bpath)?;
        Some(TimeBoundsValues {
            variable_name: bvar.name.clone(),
            values: bvalues,
            width,
            is_climatology,
        })
    } else {
        None
    };

    Ok(TimeSliceInput {
        units,
        calendar,
        values,
        bounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cf::time::{decode_time_exact, CfDate, CfTimeOfDay};

    fn dt(cal: CfCalendar, date: (i32, u8, u8), time: (u8, u8, u8, u32)) -> CfDateTime {
        CfDateTime::new(
            cal,
            CfDate::new(date.0, date.1, date.2),
            CfTimeOfDay::new(time.0, time.1, time.2, time.3).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn rebases_heterogeneous_units_and_bounds_across_calendars() {
        for cal in [
            CfCalendar::Standard,
            CfCalendar::ProlepticGregorian,
            CfCalendar::NoLeap,
            CfCalendar::AllLeap,
            CfCalendar::Day360,
            CfCalendar::Julian,
        ] {
            let s0 = TimeSliceInput {
                units: "days since 1850-01-01 00:00:00".into(),
                calendar: cal,
                values: TimeCoordinateValues::F64(vec![0.0, 1.0]),
                bounds: Some(TimeBoundsValues {
                    variable_name: "time_bnds".into(),
                    values: TimeCoordinateValues::F64(vec![0.0, 0.5, 0.5, 1.5]),
                    width: 2,
                    is_climatology: false,
                }),
            };
            let s1 = TimeSliceInput {
                units: "hours since 1900-01-01 00:00:00".into(),
                calendar: cal,
                values: TimeCoordinateValues::F64(vec![0.0, 24.0]),
                bounds: Some(TimeBoundsValues {
                    variable_name: "time_bnds".into(),
                    values: TimeCoordinateValues::F64(vec![-12.0, 12.0, 12.0, 36.0]),
                    width: 2,
                    is_climatology: false,
                }),
            };
            let s2 = TimeSliceInput {
                units: "seconds since 2000-01-01 00:00:00".into(),
                calendar: cal,
                values: TimeCoordinateValues::F64(vec![0.0, 43_200.0]),
                bounds: Some(TimeBoundsValues {
                    variable_name: "time_bnds".into(),
                    values: TimeCoordinateValues::F64(vec![0.0, 43_200.0, 43_200.0, 86_400.0]),
                    width: 2,
                    is_climatology: false,
                }),
            };
            let plan = plan_time_rebase(&[s0, s1, s2], &TimeRebaseOptions::default()).unwrap();
            assert!(plan.diagnostics.is_empty());
            let TimeCoordinateValues::F64(vals) = plan.concatenated_values() else {
                panic!("expected f64");
            };
            let TimeCoordinateValues::F64(bnds) = plan.concatenated_bounds().unwrap().values else {
                panic!("expected f64 bounds");
            };
            assert_eq!(
                decode_time_exact(vals[2], &plan.target_ref).unwrap(),
                dt(cal, (1900, 1, 1), (0, 0, 0, 0))
            );
            assert_eq!(
                decode_time_exact(vals[3], &plan.target_ref).unwrap(),
                dt(cal, (1900, 1, 2), (0, 0, 0, 0))
            );
            assert_eq!(
                decode_time_exact(vals[4], &plan.target_ref).unwrap(),
                dt(cal, (2000, 1, 1), (0, 0, 0, 0))
            );
            assert_eq!(
                decode_time_exact(vals[5], &plan.target_ref).unwrap(),
                dt(cal, (2000, 1, 1), (12, 0, 0, 0))
            );
            assert_eq!(
                decode_time_exact(bnds[8], &plan.target_ref).unwrap(),
                dt(cal, (2000, 1, 1), (0, 0, 0, 0))
            );
            assert_eq!(
                decode_time_exact(bnds[11], &plan.target_ref).unwrap(),
                dt(cal, (2000, 1, 2), (0, 0, 0, 0))
            );
        }
    }

    #[test]
    fn preserves_one_nanosecond_precision_for_int64() {
        let s0 = TimeSliceInput {
            units: "nanoseconds since 2000-01-01 00:00:00".into(),
            calendar: CfCalendar::ProlepticGregorian,
            values: TimeCoordinateValues::I64(vec![1, 2]),
            bounds: None,
        };
        let s1 = TimeSliceInput {
            units: "seconds since 2000-01-01 00:00:01".into(),
            calendar: CfCalendar::ProlepticGregorian,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: None,
        };
        let opts = TimeRebaseOptions {
            target_unit: TargetTimeUnit::Finest,
            ..TimeRebaseOptions::default()
        };
        let plan = plan_time_rebase(&[s0, s1], &opts).unwrap();
        assert_eq!(
            plan.concatenated_values(),
            TimeCoordinateValues::I64(vec![1, 2, 1_000_000_000])
        );
    }

    #[test]
    fn rejects_mismatched_calendars_and_reports_diagnostics() {
        let a = TimeSliceInput {
            units: "days since 2000-01-01".into(),
            calendar: CfCalendar::NoLeap,
            values: TimeCoordinateValues::I64(vec![0, 1, 2]),
            bounds: None,
        };
        let b = TimeSliceInput {
            units: "days since 2000-01-01".into(),
            calendar: CfCalendar::Day360,
            values: TimeCoordinateValues::I64(vec![3]),
            bounds: None,
        };
        assert!(plan_time_rebase(&[a.clone(), b], &TimeRebaseOptions::default()).is_err());

        let c = TimeSliceInput {
            units: "days since 2000-01-01".into(),
            calendar: CfCalendar::NoLeap,
            values: TimeCoordinateValues::I64(vec![1, 1, 5]),
            bounds: None,
        };
        let opts = TimeRebaseOptions {
            expected_step_nanos: Some(NANOS_PER_DAY),
            ..TimeRebaseOptions::default()
        };
        let plan = plan_time_rebase(&[a, c], &opts).unwrap();
        assert!(plan
            .diagnostics
            .iter()
            .any(|d| matches!(d, TimeSequenceDiagnostic::Overlap { .. })));
        assert!(plan
            .diagnostics
            .iter()
            .any(|d| matches!(d, TimeSequenceDiagnostic::Duplicate { .. })));
        assert!(plan
            .diagnostics
            .iter()
            .any(|d| matches!(d, TimeSequenceDiagnostic::Gap { .. })));
        assert!(plan
            .diagnostics
            .iter()
            .any(|d| matches!(d, TimeSequenceDiagnostic::NonMonotonic { .. })));
    }

    #[test]
    fn detects_f32_precision_loss_unless_promoted() {
        let s0 = TimeSliceInput {
            units: "seconds since 2000-01-01".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::F32(vec![0.0, 1.0]),
            bounds: None,
        };
        let s1 = TimeSliceInput {
            units: "days since 2001-01-01".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::F32(vec![0.0]),
            bounds: None,
        };
        // 366 days * 86400 s + 1 s = 31_622_401 s exceeds f32 exact integer range (2^24).
        let s2 = TimeSliceInput {
            units: "seconds since 2001-01-01".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::F32(vec![1.0]),
            bounds: None,
        };
        assert!(plan_time_rebase(
            &[s0.clone(), s1.clone(), s2.clone()],
            &TimeRebaseOptions::default()
        )
        .is_err());

        let promoted = plan_time_rebase(
            &[s0, s1, s2],
            &TimeRebaseOptions {
                promotion_policy: DtypePromotionPolicy::PromoteIfNeeded,
                ..TimeRebaseOptions::default()
            },
        )
        .unwrap();
        assert!(promoted.promoted_dtype);
        assert_eq!(promoted.target_dtype, TargetTimeDtype::F64);
    }

    #[test]
    fn allows_standard_and_proleptic_post_reform_only() {
        let s0 = TimeSliceInput {
            units: "days since 2000-01-01".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: None,
        };
        let s1 = TimeSliceInput {
            units: "days since 2000-01-02".into(),
            calendar: CfCalendar::ProlepticGregorian,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: None,
        };
        let plan = plan_time_rebase(
            &[s0, s1],
            &TimeRebaseOptions {
                calendar_policy: CalendarMismatchPolicy::AllowStandardProlepticPostReform,
                ..TimeRebaseOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            plan.concatenated_values(),
            TimeCoordinateValues::I64(vec![0, 1])
        );

        let pre = TimeSliceInput {
            units: "days since 1500-01-01".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: None,
        };
        let post = TimeSliceInput {
            units: "days since 2000-01-01".into(),
            calendar: CfCalendar::ProlepticGregorian,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: None,
        };
        assert!(plan_time_rebase(
            &[pre, post],
            &TimeRebaseOptions {
                calendar_policy: CalendarMismatchPolicy::AllowStandardProlepticPostReform,
                ..TimeRebaseOptions::default()
            },
        )
        .is_err());

        // Coordinate on 1582-10-15 with pre-reform bound on 1582-10-01 must fail.
        let post_with_pre_bound = TimeSliceInput {
            units: "days since 1582-10-15".into(),
            calendar: CfCalendar::ProlepticGregorian,
            values: TimeCoordinateValues::I64(vec![0]),
            bounds: Some(TimeBoundsValues {
                variable_name: "time_bnds".into(),
                values: TimeCoordinateValues::I64(vec![-14, 0]),
                width: 2,
                is_climatology: false,
            }),
        };
        let std_post = TimeSliceInput {
            units: "days since 1582-10-15".into(),
            calendar: CfCalendar::Standard,
            values: TimeCoordinateValues::I64(vec![1]),
            bounds: Some(TimeBoundsValues {
                variable_name: "time_bnds".into(),
                values: TimeCoordinateValues::I64(vec![0, 2]),
                width: 2,
                is_climatology: false,
            }),
        };
        assert!(plan_time_rebase(
            &[post_with_pre_bound, std_post],
            &TimeRebaseOptions {
                calendar_policy: CalendarMismatchPolicy::AllowStandardProlepticPostReform,
                ..TimeRebaseOptions::default()
            },
        )
        .is_err());
    }
}
