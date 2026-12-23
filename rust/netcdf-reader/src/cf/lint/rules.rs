//! CF Conventions (1.0–1.13) compliance rules reusing `netcdf-reader::cf` parsers.

use crate::cf::axes::{identify_axis, parse_coordinates_attribute, CfAxisType};
use crate::cf::bounds::{
    find_ancillary_variables_in_tree, find_bounds_variable_in_tree,
    find_climatology_variable_in_tree, parse_cell_methods, parse_formula_terms,
};
use crate::cf::cfa::{is_cfa_aggregation_variable, parse_aggregated_dimensions};
use crate::cf::crs::{parse_grid_mapping_attr, parse_grid_mapping_checked};
use crate::cf::dsg::DsgFeatureType;
use crate::cf::grids::{discover_sgrid_topologies, discover_ugrid_topologies};
use crate::cf::lint::standard_names::{
    is_valid_modifier, is_valid_standard_name_syntax, split_standard_name, StandardNameTable,
};
use crate::cf::lint::udunits::parse_unit_with_calendar;
use crate::cf::lint::{CfVersion, LintDiagnostic, LintLocation, LintOptions, LintReport, Severity};
use crate::cf::time::{
    is_char_time_variable, parse_time_kind, split_epoch_date_time, split_time_and_tz,
    split_time_units, CfCalendar, CfTimeKind, CfTimeUnit,
};
use crate::cf::{ancestor_group_paths, read_raw_integer_array, split_whitespace_names};
use crate::error::Result;
use crate::types::{NcAttrValue, NcGroup, NcType, NcVariable};
use crate::NcFile;

const RECOMMENDED_GLOBAL_ATTRS: &[&str] = &[
    "title",
    "institution",
    "source",
    "history",
    "references",
    "comment",
];

const VALID_CELL_METHODS: &[&str] = &[
    "point",
    "sum",
    "maximum",
    "maximum_absolute_value",
    "median",
    "mid_range",
    "minimum",
    "minimum_absolute_value",
    "mean",
    "mean_absolute_value",
    "mean_of_upper_decile",
    "mode",
    "range",
    "root_mean_square",
    "standard_deviation",
    "variance",
];

const QUANTIZATION_ALGORITHMS: &[&str] =
    &["bitgroom", "bitround", "digitround", "granular_bitround"];

struct LintCtx<'a> {
    file: &'a NcFile,
    root: &'a NcGroup,
    opts: &'a LintOptions,
    cf_version: CfVersion,
    table: StandardNameTable,
    diagnostics: Vec<LintDiagnostic>,
}

impl<'a> LintCtx<'a> {
    #[cold]
    #[inline(never)]
    fn loc(&self, group: &str, variable: Option<&str>, attribute: Option<&str>) -> LintLocation {
        LintLocation {
            file: self.opts.file_label.clone(),
            group: group.to_string(),
            variable: variable.map(str::to_string),
            attribute: attribute.map(str::to_string),
        }
    }

    #[inline]
    fn emit(
        &mut self,
        rule_id: &str,
        cf_min_version: CfVersion,
        severity: Severity,
        location: LintLocation,
        message: impl Into<String>,
        suggestion: Option<&str>,
    ) {
        self.emit_inner(
            rule_id,
            cf_min_version,
            severity,
            location,
            message.into(),
            suggestion,
        );
    }

    #[cold]
    #[inline(never)]
    fn emit_inner(
        &mut self,
        rule_id: &str,
        cf_min_version: CfVersion,
        severity: Severity,
        location: LintLocation,
        message: String,
        suggestion: Option<&str>,
    ) {
        self.diagnostics.push(LintDiagnostic {
            rule_id: rule_id.to_string(),
            cf_min_version,
            severity,
            location,
            message,
            suggestion: suggestion.map(str::to_string),
        });
    }

    fn var_in_tree_with_group(
        &self,
        var_path: &str,
        target: &str,
    ) -> Option<(String, &'a NcVariable)> {
        ancestor_group_paths(self.root, var_path)
            .into_iter()
            .find_map(|(gp, g)| {
                g.variables.iter().find(|v| v.name == target).map(|v| {
                    let display = if gp.is_empty() {
                        "/".to_string()
                    } else {
                        format!("/{gp}")
                    };
                    (display, v)
                })
            })
    }

    fn var_in_tree(&self, var_path: &str, target: &str) -> Option<&'a NcVariable> {
        self.var_in_tree_with_group(var_path, target)
            .map(|(_, v)| v)
    }
}

fn join_group_path(parent: &str, child: &str) -> String {
    if parent == "/" {
        format!("/{child}")
    } else {
        format!("{parent}/{child}")
    }
}

fn join_var_path(group_path: &str, var_name: &str) -> String {
    if group_path == "/" {
        var_name.to_string()
    } else {
        format!("{}/{}", group_path.trim_start_matches('/'), var_name)
    }
}

fn attr_value_dtype(val: &NcAttrValue) -> Option<NcType> {
    match val {
        NcAttrValue::Bytes(_) => Some(NcType::Byte),
        NcAttrValue::UBytes(_) => Some(NcType::UByte),
        NcAttrValue::Chars(_) => Some(NcType::Char),
        NcAttrValue::Shorts(_) => Some(NcType::Short),
        NcAttrValue::UShorts(_) => Some(NcType::UShort),
        NcAttrValue::Ints(_) => Some(NcType::Int),
        NcAttrValue::UInts(_) => Some(NcType::UInt),
        NcAttrValue::Int64s(_) => Some(NcType::Int64),
        NcAttrValue::UInt64s(_) => Some(NcType::UInt64),
        NcAttrValue::Floats(_) => Some(NcType::Float),
        NcAttrValue::Doubles(_) => Some(NcType::Double),
        NcAttrValue::Strings(_) => Some(NcType::String),
        NcAttrValue::UserDefined { dtype, .. } => Some(dtype.clone()),
    }
}

fn attr_len(val: &NcAttrValue) -> usize {
    match val {
        NcAttrValue::Bytes(v) => v.len(),
        NcAttrValue::UBytes(v) => v.len(),
        NcAttrValue::Chars(s) => s.len(),
        NcAttrValue::Shorts(v) => v.len(),
        NcAttrValue::UShorts(v) => v.len(),
        NcAttrValue::Ints(v) => v.len(),
        NcAttrValue::UInts(v) => v.len(),
        NcAttrValue::Int64s(v) => v.len(),
        NcAttrValue::UInt64s(v) => v.len(),
        NcAttrValue::Floats(v) => v.len(),
        NcAttrValue::Doubles(v) => v.len(),
        NcAttrValue::Strings(v) => v.len(),
        NcAttrValue::UserDefined { values, .. } => values.len(),
    }
}

fn attr_has_zero_int(val: &NcAttrValue) -> bool {
    match val {
        NcAttrValue::Bytes(v) => v.contains(&0),
        NcAttrValue::UBytes(v) => v.contains(&0),
        NcAttrValue::Shorts(v) => v.contains(&0),
        NcAttrValue::UShorts(v) => v.contains(&0),
        NcAttrValue::Ints(v) => v.contains(&0),
        NcAttrValue::UInts(v) => v.contains(&0),
        NcAttrValue::Int64s(v) => v.contains(&0),
        NcAttrValue::UInt64s(v) => v.contains(&0),
        _ => false,
    }
}

fn is_integer_dtype(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
    )
}

fn is_float_dtype(dtype: &NcType) -> bool {
    matches!(dtype, NcType::Float | NcType::Double)
}

fn detect_conventions(root: &NcGroup) -> (Option<String>, Option<CfVersion>) {
    let raw = root
        .attributes
        .iter()
        .find(|a| a.name == "Conventions")
        .and_then(|a| a.value.as_string());
    let Some(text) = raw else {
        return (None, None);
    };
    let parsed = text
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .find_map(|tok| {
            let t = tok.trim();
            if t.starts_with("CF-") || t.starts_with("cf-") {
                CfVersion::parse(t).ok()
            } else {
                None
            }
        });
    (Some(text), parsed)
}

pub(crate) fn run_lint(file: &NcFile, opts: &LintOptions) -> Result<LintReport> {
    let root = file.root_group()?;
    let (declared_conventions, detected_version) = detect_conventions(root);
    let cf_version = opts
        .cf_version
        .or(detected_version)
        .unwrap_or(CfVersion::CF_1_12);
    let table = opts
        .standard_name_table
        .clone()
        .unwrap_or_else(StandardNameTable::builtin_snapshot);

    let mut ctx = LintCtx {
        file,
        root,
        opts,
        cf_version,
        table,
        diagnostics: Vec::new(),
    };

    check_global_conventions(&mut ctx, declared_conventions.as_deref(), detected_version);
    lint_group(&mut ctx, root, "/");

    Ok(LintReport {
        file: opts.file_label.clone(),
        cf_version,
        declared_conventions,
        diagnostics: ctx.diagnostics,
    })
}

fn check_global_conventions(
    ctx: &mut LintCtx<'_>,
    declared: Option<&str>,
    detected: Option<CfVersion>,
) {
    match (declared, detected) {
        (None, _) => ctx.emit(
            "CF-CONV-001",
            CfVersion::CF_1_0,
            Severity::Warning,
            ctx.loc("/", None, Some("Conventions")),
            "missing global 'Conventions' attribute",
            Some(&format!("add global attribute Conventions = \"CF-{}\"", ctx.cf_version)),
        ),
        (Some(raw), None) => ctx.emit(
            "CF-CONV-002",
            CfVersion::CF_1_0,
            Severity::Warning,
            ctx.loc("/", None, Some("Conventions")),
            format!("global 'Conventions' value '{raw}' does not contain a supported CF-1.0..1.13 token"),
            Some("include a token such as 'CF-1.13' in Conventions"),
        ),
        (Some(_), Some(_)) => {}
    }

    if ctx.opts.check_recommended_metadata {
        for &attr_name in RECOMMENDED_GLOBAL_ATTRS {
            if !ctx.root.attributes.iter().any(|a| a.name == attr_name) {
                ctx.emit(
                    "CF-META-001",
                    CfVersion::CF_1_0,
                    Severity::Info,
                    ctx.loc("/", None, Some(attr_name)),
                    format!("recommended global attribute '{attr_name}' is missing"),
                    Some(&format!("consider setting global attribute '{attr_name}'")),
                );
            }
        }
    }
}

fn lint_group(ctx: &mut LintCtx<'_>, group: &NcGroup, group_path: &str) {
    if let Some(ft_attr) = group.attributes.iter().find(|a| a.name == "featureType") {
        match ft_attr.value.as_string() {
            Some(ft) => {
                if let Err(err) = DsgFeatureType::parse(&ft) {
                    ctx.emit(
                        "CF-DSG-001",
                        CfVersion::CF_1_0,
                        Severity::Error,
                        ctx.loc(group_path, None, Some("featureType")),
                        err.to_string(),
                        Some("use point, timeSeries, profile, trajectory, timeSeriesProfile, or trajectoryProfile"),
                    );
                }
            }
            None => ctx.emit(
                "CF-DSG-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, None, Some("featureType")),
                "'featureType' attribute must be a string",
                None,
            ),
        }
    }

    if let Err(err) = discover_ugrid_topologies(group) {
        ctx.emit(
            "CF-UGRID-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, None, None),
            format!("invalid UGRID mesh_topology: {err}"),
            None,
        );
    }
    if let Err(err) = discover_sgrid_topologies(group) {
        ctx.emit(
            "CF-UGRID-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, None, None),
            format!("invalid SGRID grid_topology: {err}"),
            None,
        );
    }

    for var in &group.variables {
        lint_variable(ctx, group_path, var);
    }

    for sub in &group.groups {
        let sub_path = join_group_path(group_path, &sub.name);
        lint_group(ctx, sub, &sub_path);
    }
}

fn lint_variable(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    let var_path = join_var_path(group_path, &var.name);
    let axis_type = identify_axis(var);

    check_axis_and_positive(ctx, group_path, var);
    let calendar = check_calendar_and_time(ctx, group_path, var, axis_type);
    check_standard_name_and_units(ctx, group_path, var, calendar);
    check_coordinates(ctx, group_path, &var_path, var);
    check_bounds_and_climatology(ctx, group_path, &var_path, var, axis_type);
    check_ancillary(ctx, group_path, &var_path, var);
    check_flags(ctx, group_path, var);
    check_grid_mapping(ctx, group_path, &var_path, var);
    check_formula_terms(ctx, group_path, &var_path, var);
    check_fill_missing_range_pack(ctx, group_path, var);
    check_quantization(ctx, group_path, &var_path, var);
    check_cell_methods(ctx, group_path, var);
    check_cfa_aggregation(ctx, group_path, &var_path, var);
    check_anomaly_reference_epoch(ctx, group_path, var);

    if ctx.opts.check_coord_monotonic && var.is_coordinate_variable() {
        check_coord_monotonicity(ctx, group_path, &var_path, var);
    }
}

fn check_axis_and_positive(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    if let Some(attr) = var.attribute("axis") {
        let ok = attr
            .value
            .as_string()
            .is_some_and(|s| matches!(s.trim(), "X" | "Y" | "Z" | "T" | "x" | "y" | "z" | "t"));
        if !ok {
            ctx.emit(
                "CF-COORD-004",
                CfVersion::CF_1_0,
                Severity::Warning,
                ctx.loc(group_path, Some(&var.name), Some("axis")),
                "invalid 'axis' attribute value; expected 'X', 'Y', 'Z', or 'T'",
                Some("set axis to one of 'X', 'Y', 'Z', 'T'"),
            );
        }
    }
    if let Some(attr) = var.attribute("positive") {
        let ok = attr
            .value
            .as_string()
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "up" | "down"));
        if !ok {
            ctx.emit(
                "CF-COORD-005",
                CfVersion::CF_1_0,
                Severity::Warning,
                ctx.loc(group_path, Some(&var.name), Some("positive")),
                "invalid 'positive' attribute value; expected 'up' or 'down'",
                Some("set positive to 'up' or 'down'"),
            );
        }
    }
}

fn check_calendar_and_time(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    var: &NcVariable,
    axis_type: CfAxisType,
) -> CfCalendar {
    let mut calendar = CfCalendar::Standard;
    let mut is_utc_or_tai_cf113 = false;
    let has_calendar_attr = var.attribute("calendar").is_some();
    if let Some(attr) = var.attribute("calendar") {
        match attr.value.as_string() {
            Some(raw) => {
                let cal_norm = raw.trim().to_ascii_lowercase();
                if matches!(cal_norm.as_str(), "utc" | "tai")
                    && ctx.cf_version >= CfVersion::CF_1_13
                {
                    calendar = CfCalendar::ProlepticGregorian;
                    is_utc_or_tai_cf113 = true;
                } else {
                    match CfCalendar::parse(&raw) {
                        Ok(cal) => calendar = cal,
                        Err(err) => ctx.emit(
                            "CF-TIME-002",
                            CfVersion::CF_1_0,
                            Severity::Error,
                            ctx.loc(group_path, Some(&var.name), Some("calendar")),
                            err.to_string(),
                            Some("use a CF calendar such as 'standard', 'proleptic_gregorian', 'noleap', 'all_leap', '360_day', 'julian', 'none', 'utc', or 'tai'"),
                        ),
                    }
                }
            }
            None => ctx.emit(
                "CF-TIME-002",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("calendar")),
                "'calendar' attribute must be a string",
                None,
            ),
        }
    }

    let units_str = var.attribute("units").and_then(|a| a.value.as_string());
    let has_since = units_str.as_deref().is_some_and(|u| {
        u.split_whitespace()
            .any(|t| t.eq_ignore_ascii_case("since"))
    });

    if has_calendar_attr && !has_since && axis_type != CfAxisType::T && !is_char_time_variable(var)
    {
        ctx.emit(
            "CF-TIME-003",
            CfVersion::CF_1_0,
            Severity::Warning,
            ctx.loc(group_path, Some(&var.name), Some("calendar")),
            "'calendar' attribute is set without CF time '<unit> since <epoch>' units",
            None,
        );
    }

    if let Some(units) = units_str.as_deref() {
        if has_since {
            if is_utc_or_tai_cf113 {
                if let Ok((_, epoch_raw)) = split_time_units(units) {
                    let (_, time_part) = split_epoch_date_time(epoch_raw);
                    if let Some(tpart) = time_part {
                        if let Ok((_, tz_nanos)) = split_time_and_tz(tpart) {
                            if tz_nanos != 0 {
                                ctx.emit(
                                    "CF-TIME-004",
                                    CfVersion::CF_1_13,
                                    Severity::Error,
                                    ctx.loc(group_path, Some(&var.name), Some("units")),
                                    format!(
                                        "CF-1.13 disallows non-zero time-zone offset in reference datetime '{epoch_raw}' for 'utc'/'tai' calendar"
                                    ),
                                    Some("express the reference epoch in UTC using 'Z' or '+00:00'"),
                                );
                            }
                        }
                    }
                }
            }
            match parse_time_kind(units, calendar) {
                Ok(Some(CfTimeKind::Since(tr))) => {
                    if matches!(
                        tr.unit,
                        CfTimeUnit::CalendarMonths
                            | CfTimeUnit::CalendarYears
                            | CfTimeUnit::CommonYears
                            | CfTimeUnit::LeapYears
                    ) && ctx.cf_version < CfVersion::CF_1_9
                    {
                        ctx.emit(
                            "CF-TIME-003",
                            CfVersion::CF_1_9,
                            Severity::Warning,
                            ctx.loc(group_path, Some(&var.name), Some("units")),
                            format!(
                                "CF-1.9 time unit in '{units}' used with declared CF-{}",
                                ctx.cf_version
                            ),
                            Some("upgrade Conventions to CF-1.9 or newer"),
                        );
                    }
                }
                Ok(_) => {}
                Err(err) => ctx.emit(
                    "CF-TIME-001",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some("units")),
                    err.to_string(),
                    Some("use '<unit> since YYYY-MM-DD[ HH:MM:SS]'"),
                ),
            }
        }
    }

    calendar
}

fn check_standard_name_and_units(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    var: &NcVariable,
    calendar: CfCalendar,
) {
    let mut parsed_units = None;
    let units_text = match var.attribute("units") {
        None => None,
        Some(attr) => match attr.value.as_string() {
            None => {
                ctx.emit(
                    "CF-UNIT-001",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some("units")),
                    "'units' attribute must be a string",
                    None,
                );
                None
            }
            Some(u) => {
                let has_since = u
                    .split_whitespace()
                    .any(|t| t.eq_ignore_ascii_case("since"));
                match parse_unit_with_calendar(&u, calendar) {
                    Ok(dim) => parsed_units = Some(dim),
                    Err(err) => {
                        // Avoid double-reporting time `since` errors already emitted as CF-TIME-001.
                        if !has_since {
                            ctx.emit(
                                "CF-UNIT-001",
                                CfVersion::CF_1_0,
                                Severity::Error,
                                ctx.loc(group_path, Some(&var.name), Some("units")),
                                err.to_string(),
                                Some("use a valid UDUNITS-2 unit expression"),
                            );
                        }
                    }
                }
                Some(u)
            }
        },
    };

    if !ctx.opts.check_standard_names {
        return;
    }
    let Some(sn_attr) = var.attribute("standard_name") else {
        return;
    };
    let Some(raw_sn) = sn_attr.value.as_string() else {
        ctx.emit(
            "CF-STDNAME-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("standard_name")),
            "'standard_name' attribute must be a string",
            None,
        );
        return;
    };

    let Some((base, modifier)) = split_standard_name(&raw_sn) else {
        ctx.emit(
            "CF-STDNAME-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("standard_name")),
            format!("invalid standard_name syntax '{raw_sn}'"),
            Some("use lowercase ASCII letters, digits, and single underscores"),
        );
        return;
    };
    if !is_valid_standard_name_syntax(base) {
        ctx.emit(
            "CF-STDNAME-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("standard_name")),
            format!("invalid standard_name syntax '{raw_sn}'"),
            Some("use lowercase ASCII letters, digits, and single underscores"),
        );
        return;
    }
    if let Some(mod_name) = modifier {
        if !is_valid_modifier(mod_name) {
            ctx.emit(
                "CF-STDNAME-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("standard_name")),
                format!("unknown standard_name modifier '{mod_name}'"),
                Some("use a CF Appendix C modifier such as 'status_flag' or 'standard_error'"),
            );
            return;
        }
    }

    let Some(canonical) = ctx.table.lookup(base) else {
        let sev = if ctx.table.is_authoritative() {
            Severity::Error
        } else {
            Severity::Warning
        };
        ctx.emit(
            "CF-STDNAME-002",
            CfVersion::CF_1_0,
            sev,
            ctx.loc(group_path, Some(&var.name), Some("standard_name")),
            format!("unknown standard_name '{base}'"),
            Some("verify spelling against the official CF Standard Name Table"),
        );
        return;
    };

    let effective_canonical = match modifier {
        Some("number_of_observations" | "status_flag") => "1",
        _ => canonical,
    };

    let Some(actual_dim) = parsed_units else {
        return;
    };
    let Ok(canon_dim) = parse_unit_with_calendar(effective_canonical, calendar) else {
        return;
    };
    let compatible = if effective_canonical == "s" && actual_dim.is_time_epoch {
        true
    } else if modifier.is_none() && base == "latitude" {
        units_text.as_deref().is_some_and(|u| {
            matches!(
                u.trim().to_ascii_lowercase().as_str(),
                "degrees_north"
                    | "degree_north"
                    | "degree_n"
                    | "degrees_n"
                    | "degreen"
                    | "degreesn"
            )
        })
    } else if modifier.is_none() && base == "longitude" {
        units_text.as_deref().is_some_and(|u| {
            matches!(
                u.trim().to_ascii_lowercase().as_str(),
                "degrees_east" | "degree_east" | "degree_e" | "degrees_e" | "degreee" | "degreese"
            )
        })
    } else {
        actual_dim.compatible(canon_dim)
    };
    if !compatible {
        ctx.emit(
            "CF-STDNAME-003",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("units")),
            format!(
                "units '{}' are incompatible with canonical units '{effective_canonical}' for standard_name '{base}'",
                units_text.as_deref().unwrap_or("")
            ),
            Some(&format!("use units dimensionally compatible with '{effective_canonical}'")),
        );
    }
}

fn check_coordinates(ctx: &mut LintCtx<'_>, group_path: &str, var_path: &str, var: &NcVariable) {
    let names = parse_coordinates_attribute(var);
    let var_dims: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
    for name in names {
        let Some(coord_var) = ctx.var_in_tree(var_path, &name) else {
            ctx.emit(
                "CF-COORD-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("coordinates")),
                format!("coordinates attribute references missing variable '{name}'"),
                None,
            );
            continue;
        };
        let dim_slice = if coord_var.dtype == NcType::Char && coord_var.ndim() > 0 {
            &coord_var.dimensions[..coord_var.ndim() - 1]
        } else {
            &coord_var.dimensions[..]
        };
        for d in dim_slice {
            if !var_dims.contains(&d.name.as_str()) {
                ctx.emit(
                    "CF-COORD-002",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some("coordinates")),
                    format!(
                        "auxiliary coordinate '{name}' uses dimension '{}' not present on '{}'",
                        d.name, var.name
                    ),
                    None,
                );
            }
        }
    }
}

fn check_bounds_and_climatology(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    var_path: &str,
    var: &NcVariable,
    axis_type: CfAxisType,
) {
    let has_bounds = var.attribute("bounds").is_some();
    let has_clim = var.attribute("climatology").is_some();
    if has_bounds && has_clim {
        ctx.emit(
            "CF-BNDS-003",
            CfVersion::CF_1_0,
            Severity::Warning,
            ctx.loc(group_path, Some(&var.name), Some("climatology")),
            "variable declares both 'bounds' and 'climatology'",
            None,
        );
    }

    if has_bounds {
        let target_name = var
            .attribute("bounds")
            .and_then(|a| a.value.as_string())
            .unwrap_or_default();
        match find_bounds_variable_in_tree(ctx.root, var, var_path) {
            None => ctx.emit(
                "CF-BNDS-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("bounds")),
                format!(
                    "bounds attribute references missing variable '{}'",
                    target_name.trim()
                ),
                None,
            ),
            Some(bvar) => check_bounds_shape(ctx, group_path, var, bvar, "bounds"),
        }
    }

    if has_clim {
        if axis_type != CfAxisType::T && axis_type != CfAxisType::Unknown {
            ctx.emit(
                "CF-BNDS-003",
                CfVersion::CF_1_0,
                Severity::Warning,
                ctx.loc(group_path, Some(&var.name), Some("climatology")),
                "'climatology' attribute is intended for time coordinates",
                None,
            );
        }
        let target_name = var
            .attribute("climatology")
            .and_then(|a| a.value.as_string())
            .unwrap_or_default();
        match find_climatology_variable_in_tree(ctx.root, var, var_path) {
            None => ctx.emit(
                "CF-BNDS-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("climatology")),
                format!(
                    "climatology attribute references missing variable '{}'",
                    target_name.trim()
                ),
                None,
            ),
            Some(cvar) => check_bounds_shape(ctx, group_path, var, cvar, "climatology"),
        }
    }
}

fn check_bounds_shape(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    coord: &NcVariable,
    bvar: &NcVariable,
    attr_name: &str,
) {
    if bvar.ndim() != coord.ndim() + 1 {
        ctx.emit(
            "CF-BNDS-002",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&coord.name), Some(attr_name)),
            format!(
                "{attr_name} variable '{}' must have rank {} (coord rank + 1), got {}",
                bvar.name,
                coord.ndim() + 1,
                bvar.ndim()
            ),
            None,
        );
        return;
    }
    let parent_dims: Vec<&str> = coord.dimensions.iter().map(|d| d.name.as_str()).collect();
    let b_prefix: Vec<&str> = bvar.dimensions[..coord.ndim()]
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    if b_prefix != parent_dims {
        ctx.emit(
            "CF-BNDS-002",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&coord.name), Some(attr_name)),
            format!(
                "{attr_name} variable '{}' leading dimensions {b_prefix:?} do not match coordinate dimensions {parent_dims:?}",
                bvar.name
            ),
            None,
        );
    }
    if coord.ndim() <= 1 {
        if let Some(nv) = bvar.dimensions.last() {
            if nv.size != 2 {
                ctx.emit(
                    "CF-BNDS-002",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&coord.name), Some(attr_name)),
                    format!(
                        "{attr_name} variable '{}' for {}-D coordinate must have trailing vertex size 2, got {}",
                        bvar.name,
                        coord.ndim(),
                        nv.size
                    ),
                    None,
                );
            }
        }
    }
}

fn check_ancillary(ctx: &mut LintCtx<'_>, group_path: &str, var_path: &str, var: &NcVariable) {
    let Some(raw) = var
        .attribute("ancillary_variables")
        .and_then(|a| a.value.as_string())
    else {
        return;
    };
    let expected = split_whitespace_names(&raw);
    let resolved = find_ancillary_variables_in_tree(ctx.root, var, var_path);
    for name in expected {
        if !resolved.iter().any(|v| v.name == name) {
            ctx.emit(
                "CF-ANC-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("ancillary_variables")),
                format!("ancillary_variables references missing variable '{name}'"),
                None,
            );
        }
    }
}

fn check_flags(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    let fv = var.attribute("flag_values");
    let fm = var.attribute("flag_masks");
    let meanings = var.attribute("flag_meanings");
    if fv.is_none() && fm.is_none() && meanings.is_none() {
        return;
    }

    for (name, attr_opt) in [("flag_values", fv), ("flag_masks", fm)] {
        if let Some(attr) = attr_opt {
            if attr_value_dtype(&attr.value).as_ref() != Some(&var.dtype) {
                ctx.emit(
                    "CF-FLAG-001",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some(name)),
                    format!(
                        "'{name}' dtype does not match variable dtype {:?}",
                        var.dtype
                    ),
                    None,
                );
            }
        }
    }

    if let Some(attr) = fm {
        let dtype_opt = attr_value_dtype(&attr.value);
        if !dtype_opt.as_ref().is_some_and(is_integer_dtype) {
            ctx.emit(
                "CF-FLAG-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("flag_masks")),
                format!("'flag_masks' must have an integer dtype, got {dtype_opt:?}"),
                None,
            );
        } else if attr_has_zero_int(&attr.value) {
            ctx.emit(
                "CF-FLAG-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("flag_masks")),
                "'flag_masks' entries must be non-zero",
                None,
            );
        }
    }

    if (fv.is_some() || fm.is_some()) && meanings.is_none() {
        ctx.emit(
            "CF-FLAG-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("flag_meanings")),
            "'flag_values' and/or 'flag_masks' require a companion 'flag_meanings' attribute",
            None,
        );
    }

    if let Some(m_attr) = meanings {
        let Some(text) = m_attr.value.as_string() else {
            ctx.emit(
                "CF-FLAG-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("flag_meanings")),
                "'flag_meanings' attribute must be a string",
                None,
            );
            return;
        };
        let count = text.split_whitespace().count();
        if fv.is_none() && fm.is_none() {
            ctx.emit(
                "CF-FLAG-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("flag_meanings")),
                "'flag_meanings' requires 'flag_values' and/or 'flag_masks'",
                None,
            );
        } else {
            if let Some(attr) = fv {
                let len = attr_len(&attr.value);
                if count != len {
                    ctx.emit(
                        "CF-FLAG-001",
                        CfVersion::CF_1_0,
                        Severity::Error,
                        ctx.loc(group_path, Some(&var.name), Some("flag_meanings")),
                        format!("'flag_meanings' has {count} entries, expected {len} matching 'flag_values'"),
                        None,
                    );
                }
            }
            if let Some(attr) = fm {
                let len = attr_len(&attr.value);
                if count != len {
                    ctx.emit(
                        "CF-FLAG-001",
                        CfVersion::CF_1_0,
                        Severity::Error,
                        ctx.loc(group_path, Some(&var.name), Some("flag_meanings")),
                        format!("'flag_meanings' has {count} entries, expected {len} matching 'flag_masks'"),
                        None,
                    );
                }
            }
        }
    }
}

fn check_grid_mapping(ctx: &mut LintCtx<'_>, group_path: &str, var_path: &str, var: &NcVariable) {
    let Some(attr) = var.attribute("grid_mapping") else {
        return;
    };
    let Some(raw) = attr.value.as_string() else {
        ctx.emit(
            "CF-GRID-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("grid_mapping")),
            "'grid_mapping' attribute must be a string",
            None,
        );
        return;
    };
    let refs = parse_grid_mapping_attr(&raw);
    if refs.is_empty() {
        ctx.emit(
            "CF-GRID-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("grid_mapping")),
            format!("empty or malformed 'grid_mapping' attribute '{raw}'"),
            None,
        );
        return;
    }
    for g_ref in refs {
        let Some((gm_group_path, gm_var)) =
            ctx.var_in_tree_with_group(var_path, &g_ref.variable_name)
        else {
            ctx.emit(
                "CF-GRID-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("grid_mapping")),
                format!(
                    "grid_mapping references missing variable '{}'",
                    g_ref.variable_name
                ),
                None,
            );
            continue;
        };
        if gm_var.attribute("grid_mapping_name").is_none() {
            ctx.emit(
                "CF-GRID-002",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(
                    &gm_group_path,
                    Some(&gm_var.name),
                    Some("grid_mapping_name"),
                ),
                format!(
                    "grid mapping variable '{}' is missing 'grid_mapping_name'",
                    gm_var.name
                ),
                None,
            );
            continue;
        }
        match parse_grid_mapping_checked(gm_var) {
            Ok(crs) => {
                if crs.grid_mapping_name == "healpix" && ctx.cf_version < CfVersion::CF_1_12 {
                    ctx.emit(
                        "CF-GRID-003",
                        CfVersion::CF_1_12,
                        Severity::Warning,
                        ctx.loc(
                            &gm_group_path,
                            Some(&gm_var.name),
                            Some("grid_mapping_name"),
                        ),
                        format!(
                            "'healpix' grid_mapping requires CF-1.12+, declared CF-{}",
                            ctx.cf_version
                        ),
                        Some("upgrade Conventions to CF-1.12"),
                    );
                }
            }
            Err(err) => ctx.emit(
                "CF-GRID-002",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(
                    &gm_group_path,
                    Some(&gm_var.name),
                    Some("grid_mapping_name"),
                ),
                err.to_string(),
                None,
            ),
        }
    }
}

fn check_formula_terms(ctx: &mut LintCtx<'_>, group_path: &str, var_path: &str, var: &NcVariable) {
    let Some(raw) = var
        .attribute("formula_terms")
        .and_then(|a| a.value.as_string())
    else {
        return;
    };
    let pairs = match parse_formula_terms(&raw) {
        Ok(p) => p,
        Err(err) => {
            ctx.emit(
                "CF-FORM-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("formula_terms")),
                err.to_string(),
                Some("use '<term>: <var_name> ...' syntax"),
            );
            return;
        }
    };
    for (term, target) in pairs {
        if ctx.var_in_tree(var_path, &target).is_none() {
            ctx.emit(
                "CF-FORM-002",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("formula_terms")),
                format!("formula_terms entry '{term}' references missing variable '{target}'"),
                None,
            );
        }
    }
}

fn check_fill_missing_range_pack(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    if let Some(attr) = var.attribute("_FillValue") {
        if attr_value_dtype(&attr.value).as_ref() != Some(&var.dtype) {
            ctx.emit(
                "CF-FILL-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("_FillValue")),
                format!(
                    "'_FillValue' dtype {:?} does not match variable dtype {:?}",
                    attr_value_dtype(&attr.value),
                    var.dtype
                ),
                Some("store '_FillValue' with the exact same dtype as the variable"),
            );
        } else if attr_len(&attr.value) != 1 {
            ctx.emit(
                "CF-FILL-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("_FillValue")),
                format!(
                    "'_FillValue' must be scalar (length 1), got {}",
                    attr_len(&attr.value)
                ),
                None,
            );
        }
    }

    if let Some(attr) = var.attribute("missing_value") {
        if attr_value_dtype(&attr.value).as_ref() != Some(&var.dtype) {
            ctx.emit(
                "CF-FILL-002",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("missing_value")),
                format!(
                    "'missing_value' dtype {:?} does not match variable dtype {:?}",
                    attr_value_dtype(&attr.value),
                    var.dtype
                ),
                None,
            );
        }
    }

    let vr = var.attribute("valid_range");
    let vmin = var.attribute("valid_min");
    let vmax = var.attribute("valid_max");
    if vr.is_some() && (vmin.is_some() || vmax.is_some()) {
        ctx.emit(
            "CF-RANGE-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("valid_range")),
            "'valid_range' must not be combined with 'valid_min' or 'valid_max'",
            None,
        );
    }
    let sign = crate::unpack::SignParams::from_variable(var);
    let has_packing =
        var.attribute("scale_factor").is_some() || var.attribute("add_offset").is_some();
    let normalize_bound = |attr_dtype: &NcType, raw: crate::masked::MaskScalar| {
        if has_packing && crate::masked::is_wider_float_than(attr_dtype, &var.dtype) {
            raw
        } else {
            crate::masked::normalize_stored_scalar(raw, &var.dtype, sign)
        }
    };
    if let Some(attr) = vr {
        match crate::masked::mask_scalars_from_attr_value(&attr.value) {
            Some((attr_dtype, vals)) if vals.len() == 2 => {
                if vals[0].is_nan() || vals[1].is_nan() {
                    ctx.emit(
                        "CF-RANGE-001",
                        CfVersion::CF_1_0,
                        Severity::Error,
                        ctx.loc(group_path, Some(&var.name), Some("valid_range")),
                        "'valid_range' must not contain NaN",
                        None,
                    );
                } else {
                    let lo = normalize_bound(&attr_dtype, vals[0]);
                    let hi = normalize_bound(&attr_dtype, vals[1]);
                    if crate::masked::cmp_mask_scalar(lo, hi) == Some(std::cmp::Ordering::Greater) {
                        ctx.emit(
                            "CF-RANGE-001",
                            CfVersion::CF_1_0,
                            Severity::Error,
                            ctx.loc(group_path, Some(&var.name), Some("valid_range")),
                            format!(
                                "'valid_range' is inverted: {} > {}",
                                lo.as_f64_lossy(),
                                hi.as_f64_lossy()
                            ),
                            None,
                        );
                    }
                }
            }
            _ => ctx.emit(
                "CF-RANGE-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("valid_range")),
                "'valid_range' must be a numeric vector of length 2",
                None,
            ),
        }
    }
    let mut parse_scalar_bound = |name: &str, attr_opt: Option<&crate::types::NcAttribute>| {
        let attr = attr_opt?;
        match crate::masked::mask_scalars_from_attr_value(&attr.value) {
            Some((attr_dtype, vals)) if vals.len() == 1 => {
                let bound = normalize_bound(&attr_dtype, vals[0]);
                if bound.is_nan() {
                    ctx.emit(
                        "CF-RANGE-001",
                        CfVersion::CF_1_0,
                        Severity::Error,
                        ctx.loc(group_path, Some(&var.name), Some(name)),
                        format!("'{name}' must not be NaN"),
                        None,
                    );
                    None
                } else {
                    Some(bound)
                }
            }
            _ => {
                ctx.emit(
                    "CF-RANGE-001",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some(name)),
                    format!("'{name}' must be a scalar numeric value"),
                    None,
                );
                None
            }
        }
    };
    let vmin_val = parse_scalar_bound("valid_min", vmin);
    let vmax_val = parse_scalar_bound("valid_max", vmax);
    if let (Some(a), Some(b)) = (vmin_val, vmax_val) {
        if crate::masked::cmp_mask_scalar(a, b) == Some(std::cmp::Ordering::Greater) {
            ctx.emit(
                "CF-RANGE-001",
                CfVersion::CF_1_0,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("valid_min")),
                format!(
                    "'valid_min' ({}) exceeds 'valid_max' ({})",
                    a.as_f64_lossy(),
                    b.as_f64_lossy()
                ),
                None,
            );
        }
    }

    let sf = var.attribute("scale_factor");
    let ao = var.attribute("add_offset");
    for (name, attr_opt) in [("scale_factor", sf), ("add_offset", ao)] {
        if let Some(attr) = attr_opt {
            if attr.value.as_f64().is_none() || attr_len(&attr.value) != 1 {
                ctx.emit(
                    "CF-PACK-001",
                    CfVersion::CF_1_0,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some(name)),
                    format!("'{name}' must be a scalar numeric value"),
                    None,
                );
            } else if is_float_dtype(&var.dtype)
                && attr_value_dtype(&attr.value)
                    .as_ref()
                    .is_some_and(is_integer_dtype)
            {
                ctx.emit(
                    "CF-PACK-001",
                    CfVersion::CF_1_0,
                    Severity::Warning,
                    ctx.loc(group_path, Some(&var.name), Some(name)),
                    format!("integer '{name}' on floating-point variable '{}'", var.name),
                    None,
                );
            }
        }
    }
    if let (Some(sf_a), Some(ao_a)) = (sf, ao) {
        if attr_value_dtype(&sf_a.value) != attr_value_dtype(&ao_a.value) {
            ctx.emit(
                "CF-PACK-001",
                CfVersion::CF_1_0,
                Severity::Warning,
                ctx.loc(group_path, Some(&var.name), Some("scale_factor")),
                "'scale_factor' and 'add_offset' have different data types",
                None,
            );
        }
    }
}

fn check_quantization(ctx: &mut LintCtx<'_>, group_path: &str, var_path: &str, var: &NcVariable) {
    let q_attr = var.attribute("quantization");
    let nsb = var.attribute("quantization_nsb");
    let nsd = var.attribute("quantization_nsd");
    if (q_attr.is_some() || nsb.is_some() || nsd.is_some()) && ctx.cf_version < CfVersion::CF_1_12 {
        ctx.emit(
            "CF-QUANT-002",
            CfVersion::CF_1_12,
            Severity::Warning,
            ctx.loc(group_path, Some(&var.name), Some("quantization")),
            format!(
                "quantization attributes require CF-1.12+, declared CF-{}",
                ctx.cf_version
            ),
            Some("upgrade Conventions to CF-1.12"),
        );
    }
    if nsb.is_some() && nsd.is_some() {
        ctx.emit(
            "CF-QUANT-001",
            CfVersion::CF_1_12,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("quantization_nsb")),
            "'quantization_nsb' and 'quantization_nsd' are mutually exclusive",
            None,
        );
    }
    for (name, attr_opt) in [("quantization_nsb", nsb), ("quantization_nsd", nsd)] {
        if let Some(attr) = attr_opt {
            let valid = attr_len(&attr.value) == 1
                && attr_value_dtype(&attr.value)
                    .as_ref()
                    .is_some_and(is_integer_dtype)
                && attr.value.as_f64().is_some_and(|v| v > 0.0);
            if !valid {
                ctx.emit(
                    "CF-QUANT-001",
                    CfVersion::CF_1_12,
                    Severity::Error,
                    ctx.loc(group_path, Some(&var.name), Some(name)),
                    format!("'{name}' must be a positive integer scalar"),
                    None,
                );
            }
        }
    }
    if let Some(attr) = q_attr {
        let Some(target) = attr.value.as_string() else {
            ctx.emit(
                "CF-QUANT-001",
                CfVersion::CF_1_12,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("quantization")),
                "'quantization' attribute must be a string naming a container variable",
                None,
            );
            return;
        };
        let Some((q_group_path, qvar)) = ctx.var_in_tree_with_group(var_path, target.trim()) else {
            ctx.emit(
                "CF-QUANT-001",
                CfVersion::CF_1_12,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("quantization")),
                format!(
                    "quantization references missing container variable '{}'",
                    target.trim()
                ),
                None,
            );
            return;
        };
        match qvar.attribute("algorithm").and_then(|a| a.value.as_string()) {
            Some(alg) if QUANTIZATION_ALGORITHMS.contains(&alg.trim()) => {}
            _ => ctx.emit(
                "CF-QUANT-001",
                CfVersion::CF_1_12,
                Severity::Error,
                ctx.loc(&q_group_path, Some(&qvar.name), Some("algorithm")),
                "quantization container variable must declare a valid 'algorithm' (bitgroom, bitround, digitround, or granular_bitround)",
                None,
            ),
        }
        if qvar.attribute("implementation").is_none() {
            ctx.emit(
                "CF-QUANT-001",
                CfVersion::CF_1_12,
                Severity::Error,
                ctx.loc(&q_group_path, Some(&qvar.name), Some("implementation")),
                "quantization container variable is missing required 'implementation' attribute",
                None,
            );
        }
    }
}

fn check_cell_methods(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    let Some(attr) = var.attribute("cell_methods") else {
        return;
    };
    let Some(raw) = attr.value.as_string() else {
        let msg = match &attr.value {
            crate::types::NcAttrValue::Strings(vals) if vals.len() > 1 => {
                "'cell_methods' must be a single string, not a multi-element string array"
            }
            _ => "'cell_methods' attribute must be a string",
        };
        ctx.emit(
            "CF-CELL-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("cell_methods")),
            msg,
            None,
        );
        return;
    };
    match parse_cell_methods(&raw) {
        Err(err) => ctx.emit(
            "CF-CELL-001",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("cell_methods")),
            err.to_string(),
            Some("use '<name>: <method> [(comment)]' syntax"),
        ),
        Ok(methods) => {
            for entry in methods {
                if !VALID_CELL_METHODS.contains(&entry.method.as_str()) {
                    ctx.emit(
                        "CF-CELL-002",
                        CfVersion::CF_1_0,
                        Severity::Warning,
                        ctx.loc(group_path, Some(&var.name), Some("cell_methods")),
                        format!("unrecognized cell_methods method '{}'", entry.method),
                        Some("use a standard CF Appendix E method such as 'mean', 'sum', 'point', 'minimum', or 'maximum'"),
                    );
                }
            }
        }
    }
}

fn check_cfa_aggregation(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    var_path: &str,
    var: &NcVariable,
) {
    if !is_cfa_aggregation_variable(var) {
        return;
    }
    if ctx.cf_version < CfVersion::CF_1_13 {
        ctx.emit(
            "CF-CFA-002",
            CfVersion::CF_1_13,
            Severity::Warning,
            ctx.loc(group_path, Some(&var.name), Some("aggregated_dimensions")),
            format!(
                "CFA aggregation variables require CF-1.13+, declared CF-{}",
                ctx.cf_version
            ),
            Some("upgrade Conventions to CF-1.13"),
        );
    }
    if var.ndim() != 0 {
        ctx.emit(
            "CF-CFA-001",
            CfVersion::CF_1_13,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), None),
            format!(
                "CF-1.13 aggregation variable '{}' must be scalar (0-D), got rank {}",
                var.name,
                var.ndim()
            ),
            None,
        );
    }
    if let Some(data_attr) = var.attribute("aggregated_data") {
        if data_attr
            .value
            .as_string()
            .is_none_or(|s| s.trim().is_empty())
        {
            ctx.emit(
                "CF-CFA-001",
                CfVersion::CF_1_13,
                Severity::Error,
                ctx.loc(group_path, Some(&var.name), Some("aggregated_data")),
                "'aggregated_data' attribute must be a non-empty string",
                None,
            );
        }
    }
    if var.attribute("aggregated_dimensions").is_none() {
        return;
    }
    match parse_aggregated_dimensions(var) {
        Err(err) => ctx.emit(
            "CF-CFA-001",
            CfVersion::CF_1_13,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("aggregated_dimensions")),
            err.to_string(),
            None,
        ),
        Ok(dims) => {
            let ancestors = ancestor_group_paths(ctx.root, var_path);
            for dname in dims {
                let found = ancestors
                    .iter()
                    .any(|(_, g)| g.dimensions.iter().any(|d| d.name == dname));
                if !found {
                    ctx.emit(
                        "CF-CFA-001",
                        CfVersion::CF_1_13,
                        Severity::Error,
                        ctx.loc(group_path, Some(&var.name), Some("aggregated_dimensions")),
                        format!("aggregated_dimensions references missing dimension '{dname}'"),
                        None,
                    );
                }
            }
        }
    }
}

fn check_anomaly_reference_epoch(ctx: &mut LintCtx<'_>, group_path: &str, var: &NcVariable) {
    if ctx.cf_version < CfVersion::CF_1_13 {
        return;
    }
    let is_ref_epoch = var
        .attribute("standard_name")
        .and_then(|a| a.value.as_string())
        .is_some_and(|s| s.trim() == "reference_epoch");
    if !is_ref_epoch {
        return;
    }
    let total_elems: Option<u64> = var
        .dimensions
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(d.size));
    if total_elems != Some(1) {
        let count_desc =
            total_elems.map_or_else(|| "overflow".to_string(), |count| count.to_string());
        ctx.emit(
            "CF-ANOM-001",
            CfVersion::CF_1_13,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), Some("standard_name")),
            format!(
                "CF-1.13 'reference_epoch' coordinate '{}' must have size 1 (scalar or length-1 dimension), got {count_desc}",
                var.name
            ),
            None,
        );
    }
}

fn check_strict_monotonic<T: PartialOrd + Copy>(
    values: &[T],
    is_finite: impl Fn(T) -> bool,
) -> Option<String> {
    if values.len() <= 1 {
        return values
            .first()
            .filter(|&&v| !is_finite(v))
            .map(|_| "coordinate contains non-finite value at index 0".to_string());
    }
    if !is_finite(values[0]) {
        return Some("coordinate contains non-finite value at index 0".to_string());
    }
    let mut dir: Option<std::cmp::Ordering> = None;
    for (i, pair) in values.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        if !is_finite(b) {
            return Some(format!(
                "coordinate contains non-finite value at index {}",
                i + 1
            ));
        }
        let Some(ord) = a.partial_cmp(&b) else {
            return Some(format!("coordinate comparison failed at index {i}"));
        };
        if ord == std::cmp::Ordering::Equal {
            return Some(format!(
                "coordinate has duplicate value at indices {i} and {}",
                i + 1
            ));
        }
        match dir {
            None => dir = Some(ord),
            Some(expected) if expected != ord => {
                return Some(format!(
                    "coordinate is not strictly monotonic at index {}",
                    i + 1
                ));
            }
            Some(_) => {}
        }
    }
    None
}

fn check_coord_monotonicity(
    ctx: &mut LintCtx<'_>,
    group_path: &str,
    var_path: &str,
    var: &NcVariable,
) {
    let violation = if is_integer_dtype(&var.dtype) {
        match read_raw_integer_array(ctx.file, var_path) {
            Ok(arr) => {
                let vals: Option<Vec<i128>> = (0..arr.len()).map(|i| arr.get_i128(i)).collect();
                match vals {
                    Some(v) => check_strict_monotonic(&v, |_| true),
                    None => Some("failed to decode integer coordinate value".to_string()),
                }
            }
            Err(err) => Some(format!("failed to read coordinate values: {err}")),
        }
    } else if is_float_dtype(&var.dtype) {
        match ctx.file.read_variable_as_f64(var_path) {
            Ok(arr) => {
                let vals = crate::array_to_vec(arr);
                check_strict_monotonic(&vals, f64::is_finite)
            }
            Err(err) => Some(format!("failed to read coordinate values: {err}")),
        }
    } else {
        None
    };

    if let Some(msg) = violation {
        ctx.emit(
            "CF-COORD-003",
            CfVersion::CF_1_0,
            Severity::Error,
            ctx.loc(group_path, Some(&var.name), None),
            msg,
            Some(
                "sort coordinate values strictly ascending or descending without duplicates or NaN",
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NcAttribute;

    fn make_var(name: &str, dtype: NcType, attributes: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: name.to_string(),
            dimensions: Vec::new(),
            dtype,
            attributes,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn ancestor_lookup_reports_defining_group_path_and_split_rejects_extra_tokens() {
        let gm = make_var("crs", NcType::Int, Vec::new());
        let quant = make_var("qmeta", NcType::Int, Vec::new());
        let data = make_var(
            "tas",
            NcType::Float,
            vec![
                NcAttribute {
                    name: "grid_mapping".to_string(),
                    value: NcAttrValue::Chars("crs".to_string()),
                },
                NcAttribute {
                    name: "quantization".to_string(),
                    value: NcAttrValue::Chars("qmeta".to_string()),
                },
            ],
        );
        let child = NcGroup {
            name: "child".to_string(),
            dimensions: Vec::new(),
            variables: vec![data],
            attributes: Vec::new(),
            groups: Vec::new(),
        };
        let root = NcGroup {
            name: "/".to_string(),
            dimensions: Vec::new(),
            variables: vec![gm, quant],
            attributes: Vec::new(),
            groups: vec![child],
        };
        let pairs = ancestor_group_paths(&root, "child/tas");
        assert_eq!(pairs[0].0, "child");
        assert_eq!(pairs[1].0, "");
        assert_eq!(
            split_standard_name("air_temperature status_flag"),
            Some(("air_temperature", Some("status_flag")))
        );
        assert_eq!(
            split_standard_name("air_temperature status_flag extra"),
            None
        );
    }

    #[test]
    fn cf113_parses_and_validates_utc_tai_cfa_cell_methods_and_reference_epoch() {
        assert_eq!(CfVersion::parse("CF-1.13").unwrap(), CfVersion::CF_1_13);
        assert_eq!(CfVersion::parse("1.13").unwrap(), CfVersion::CF_1_13);
        assert!(CfVersion::parse("CF-1.14").is_err());

        let mut opts = LintOptions::default();
        opts.cf_version = Some(CfVersion::CF_1_13);
        let dummy_file = NcFile::from_bytes(&build_minimal_cdf1()).unwrap();
        fn make_ctx<'a>(
            file: &'a NcFile,
            root: &'a NcGroup,
            opts: &'a LintOptions,
            cf_version: CfVersion,
        ) -> LintCtx<'a> {
            LintCtx {
                file,
                root,
                opts,
                cf_version,
                table: StandardNameTable::builtin_snapshot(),
                diagnostics: Vec::new(),
            }
        }

        let t_bad = make_var(
            "time_bad",
            NcType::Double,
            vec![
                NcAttribute {
                    name: "calendar".into(),
                    value: NcAttrValue::Chars("utc".into()),
                },
                NcAttribute {
                    name: "units".into(),
                    value: NcAttrValue::Chars("seconds since 2025-01-01T00:00:00+02:00".into()),
                },
            ],
        );
        let t_ok = make_var(
            "time_ok",
            NcType::Double,
            vec![
                NcAttribute {
                    name: "calendar".into(),
                    value: NcAttrValue::Chars("tai".into()),
                },
                NcAttribute {
                    name: "units".into(),
                    value: NcAttrValue::Chars("seconds since 2025-01-01T00:00:00Z".into()),
                },
            ],
        );
        let cfa_bad = make_var(
            "agg_var",
            NcType::Float,
            vec![
                NcAttribute {
                    name: "aggregated_dimensions".into(),
                    value: NcAttrValue::Chars("missing_dim".into()),
                },
                NcAttribute {
                    name: "aggregated_data".into(),
                    value: NcAttrValue::Chars(" ".into()),
                },
            ],
        );
        let cm_multi = make_var(
            "tas",
            NcType::Float,
            vec![NcAttribute {
                name: "cell_methods".into(),
                value: NcAttrValue::Strings(vec!["time: mean".into(), "area: mean".into()]),
            }],
        );
        let mut ref_epoch_bad = make_var(
            "ref_epoch",
            NcType::Double,
            vec![NcAttribute {
                name: "standard_name".into(),
                value: NcAttrValue::Chars("reference_epoch".into()),
            }],
        );
        ref_epoch_bad.dimensions.push(crate::types::NcDimension {
            name: "b".into(),
            size: 2,
            is_unlimited: false,
        });
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![crate::types::NcDimension {
                name: "b".into(),
                size: 2,
                is_unlimited: false,
            }],
            variables: vec![
                t_bad.clone(),
                t_ok.clone(),
                cfa_bad.clone(),
                cm_multi.clone(),
                ref_epoch_bad.clone(),
            ],
            attributes: Vec::new(),
            groups: Vec::new(),
        };
        let mut ctx = make_ctx(&dummy_file, &root, &opts, CfVersion::CF_1_13);
        let _ = check_calendar_and_time(&mut ctx, "/", &t_bad, CfAxisType::T);
        let _ = check_calendar_and_time(&mut ctx, "/", &t_ok, CfAxisType::T);
        check_cfa_aggregation(&mut ctx, "/", "agg_var", &cfa_bad);
        check_cell_methods(&mut ctx, "/", &cm_multi);
        check_anomaly_reference_epoch(&mut ctx, "/", &ref_epoch_bad);

        let has_rule = |id: &str, var: &str| {
            ctx.diagnostics
                .iter()
                .any(|d| d.rule_id == id && d.location.variable.as_deref() == Some(var))
        };
        assert!(has_rule("CF-TIME-004", "time_bad"));
        assert!(!has_rule("CF-TIME-004", "time_ok"));
        assert!(!has_rule("CF-TIME-002", "time_ok"));
        assert!(has_rule("CF-CFA-001", "agg_var"));
        assert!(has_rule("CF-CELL-001", "tas"));
        assert!(has_rule("CF-ANOM-001", "ref_epoch"));

        // Verify CF-1.12 emits CF-CFA-002 warning instead of silently accepting CFA.
        let opts12 = LintOptions::default();
        let mut ctx12 = make_ctx(&dummy_file, &root, &opts12, CfVersion::CF_1_12);
        check_cfa_aggregation(&mut ctx12, "/", "agg_var", &cfa_bad);
        assert!(ctx12.diagnostics.iter().any(|d| d.rule_id == "CF-CFA-002"));
    }

    fn build_minimal_cdf1() -> Vec<u8> {
        let mut buf = b"CDF\x01".to_vec();
        buf.extend_from_slice(&0u32.to_be_bytes()); // numrecs
        buf.extend_from_slice(&0u32.to_be_bytes()); // dim_list absent
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes()); // gatt_list absent
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes()); // var_list absent
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf
    }
}
