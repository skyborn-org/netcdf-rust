//! Lean CDL (`ncdump`-compatible) formatter for `netcdf-wasm`.
//!
//! Formats CDL directly from [`NcFile`] or [`WasmSummary`] using `std::fmt::Write`
//! so browser WASM builds avoid pulling `netcdf-writer` and the full `netcdf-cdl` parser.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use netcdf_core::{
    NcAttrValue, NcDimension, NcFormat, NcGroup, NcIntegerValue, NcType, NcValue, NcVariable,
    NC_FILL_BYTE, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT,
    NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_reader::{NcByteOrder, NcFile, NcStorageLayout, NcVariableStorageInfo};
use serde::{Deserialize, Serialize};

use crate::error::{Result, WasmError};
use crate::inspect::{WasmAttrValue, WasmDimension, WasmGroup, WasmSummary, WasmVariable};

/// Options controlling CDL export from [`crate::RemoteNetcdfReader::to_cdl`],
/// [`crate::RemoteNetcdfSession::step_to_cdl`], and JS `toCdl()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmCdlOptions {
    /// Emit header metadata only without a `data:` section (default `true`).
    pub header_only: bool,
    /// Emit virtual special attributes (`_Format`, `_Storage`, `_ChunkSizes`, ...).
    pub special_attrs: bool,
    /// Restrict CDL output to the named variables (leaf name or group path).
    pub variables: Option<Vec<String>>,
    /// Significant-digit precision `(float_digits, double_digits)`.
    pub precision: Option<(usize, usize)>,
    /// Dataset name printed after `netcdf ` (defaults to `"data"`).
    pub dataset_name: Option<String>,
}

impl Default for WasmCdlOptions {
    fn default() -> Self {
        Self {
            header_only: true,
            special_attrs: false,
            variables: None,
            precision: None,
            dataset_name: None,
        }
    }
}

/// Format header-only CDL directly from an already-fetched [`WasmSummary`].
pub fn format_cdl_summary(summary: &WasmSummary, options: &WasmCdlOptions) -> Result<String> {
    let mut out = String::new();
    let name = dataset_label(options.dataset_name.as_deref());
    let _ = writeln!(out, "netcdf {} {{", format_cdl_ident(name));
    write_summary_group_cdl(summary, &summary.root, "", 0, options, &mut out);
    let _ = writeln!(out, "}}");
    Ok(out)
}

/// Format CDL from an open [`NcFile`], optionally including `special_attrs` and `data:`.
pub(crate) fn format_cdl_file(file: &NcFile, options: &WasmCdlOptions) -> Result<String> {
    let root = file.root_group().map_err(WasmError::from_netcdf)?;
    let mut out = String::new();
    let name = dataset_label(options.dataset_name.as_deref());
    let _ = writeln!(out, "netcdf {} {{", format_cdl_ident(name));
    write_file_group_cdl(file, root, "", 0, options, &mut out)?;
    let _ = writeln!(out, "}}");
    Ok(out)
}

fn dataset_label(raw: Option<&str>) -> &str {
    raw.filter(|s| !s.is_empty()).unwrap_or("data")
}

fn join_path(parent: &str, child: &str) -> String {
    let p = parent.trim_matches('/');
    let c = child.trim_matches('/');
    if p.is_empty() {
        c.to_string()
    } else if c.is_empty() {
        p.to_string()
    } else {
        format!("{p}/{c}")
    }
}

fn include_variable(var_path: &str, var_name: &str, options: &WasmCdlOptions) -> bool {
    let Some(list) = &options.variables else {
        return true;
    };
    list.iter().any(|sel| {
        let trimmed = sel.trim_matches('/');
        trimmed == var_path || trimmed == var_name
    })
}

fn write_summary_group_cdl(
    summary: &WasmSummary,
    group: &WasmGroup,
    group_path: &str,
    depth: usize,
    options: &WasmCdlOptions,
    out: &mut String,
) {
    let indent = "  ".repeat(depth);
    let inner = "  ".repeat(depth + 1);
    let is_root = group_path.is_empty();

    write_summary_dimensions(&group.dimensions, &indent, &inner, out);

    let vars: Vec<&WasmVariable> = group
        .variables
        .iter()
        .filter(|v| include_variable(&v.path, &v.name, options))
        .collect();
    if !vars.is_empty() {
        let _ = writeln!(out, "{indent}variables:");
        for var in &vars {
            let dims = format_dim_list(&var.dimensions);
            let _ = writeln!(
                out,
                "{inner}{} {}{dims} ;",
                summary_type_name(&var.dtype),
                format_cdl_ident(&var.name)
            );
            for attr in &var.attributes {
                let formatted = format_wasm_attr_value(&attr.value, options.precision);
                let _ = writeln!(
                    out,
                    "{inner}\t{}:{} = {formatted} ;",
                    format_cdl_ident(&var.name),
                    format_cdl_ident(&attr.name)
                );
            }
        }
    }

    let has_special_format = is_root && options.special_attrs;
    if !group.attributes.is_empty() || has_special_format {
        let _ = writeln!(out);
        write_attr_section_header(is_root, &indent, out);
        for attr in &group.attributes {
            let formatted = format_wasm_attr_value(&attr.value, options.precision);
            let _ = writeln!(
                out,
                "{inner}\t:{} = {formatted} ;",
                format_cdl_ident(&attr.name)
            );
        }
        if has_special_format {
            let _ = writeln!(
                out,
                "{inner}\t:_Format = {} ;",
                format_cdl_string(cdl_format_name(&summary.format))
            );
        }
    }

    for child in &group.groups {
        let child_path = join_path(group_path, &child.name);
        let _ = writeln!(out);
        let _ = writeln!(out, "{indent}group: {} {{", format_cdl_ident(&child.name));
        write_summary_group_cdl(summary, child, &child_path, depth + 1, options, out);
        let _ = writeln!(out, "{indent}}} // group {}", format_cdl_ident(&child.name));
    }
}

fn write_file_group_cdl(
    file: &NcFile,
    group: &NcGroup,
    group_path: &str,
    depth: usize,
    options: &WasmCdlOptions,
    out: &mut String,
) -> Result<()> {
    let indent = "  ".repeat(depth);
    let inner = "  ".repeat(depth + 1);
    let is_root = group_path.is_empty();

    let mut registry = TypeRegistry::default();
    registry.collect_from_group(group);
    write_types_section(&registry, &indent, &inner, out);
    write_nc_dimensions(&group.dimensions, &indent, &inner, out);

    let vars: Vec<&NcVariable> = group
        .variables
        .iter()
        .filter(|v| include_variable(&join_path(group_path, &v.name), &v.name, options))
        .collect();
    if !vars.is_empty() {
        let _ = writeln!(out, "{indent}variables:");
        let is_nc4 = matches!(file.format(), NcFormat::Nc4 | NcFormat::Nc4Classic);
        for var in &vars {
            let var_path = join_path(group_path, &var.name);
            let dim_names: Vec<String> = var.dimensions.iter().map(|d| d.name.clone()).collect();
            let dims = format_dim_list(&dim_names);
            let _ = writeln!(
                out,
                "{inner}{} {}{dims} ;",
                registry.type_name(&var.dtype),
                format_cdl_ident(&var.name)
            );
            for attr in &var.attributes {
                let formatted = format_nc_attr_value(&attr.value, options.precision);
                let _ = writeln!(
                    out,
                    "{inner}\t{}:{} = {formatted} ;",
                    format_cdl_ident(&var.name),
                    format_cdl_ident(&attr.name)
                );
            }
            if options.special_attrs {
                if let Ok(info) = file.variable_storage_info(&var_path) {
                    for (attr_name, attr_val) in special_var_attrs(&info, is_nc4) {
                        let _ = writeln!(
                            out,
                            "{inner}\t{}:{attr_name} = {} ;",
                            format_cdl_ident(&var.name),
                            format_nc_attr_value(&attr_val, options.precision)
                        );
                    }
                }
            }
        }
    }

    let has_special_format = is_root && options.special_attrs;
    if !group.attributes.is_empty() || has_special_format {
        let _ = writeln!(out);
        write_attr_section_header(is_root, &indent, out);
        for attr in &group.attributes {
            let formatted = format_nc_attr_value(&attr.value, options.precision);
            let _ = writeln!(
                out,
                "{inner}\t:{} = {formatted} ;",
                format_cdl_ident(&attr.name)
            );
        }
        if has_special_format {
            let _ = writeln!(
                out,
                "{inner}\t:_Format = {} ;",
                format_cdl_string(nc_format_kind_name(file.format()))
            );
        }
    }

    if !options.header_only && !vars.is_empty() {
        let _ = writeln!(out, "{indent}data:");
        for var in vars {
            let var_path = join_path(group_path, &var.name);
            write_variable_data_cdl(file, var, &var_path, &inner, options, out)?;
        }
    }

    for child in &group.groups {
        let child_path = join_path(group_path, &child.name);
        let _ = writeln!(out);
        let _ = writeln!(out, "{indent}group: {} {{", format_cdl_ident(&child.name));
        write_file_group_cdl(file, child, &child_path, depth + 1, options, out)?;
        let _ = writeln!(out, "{indent}}} // group {}", format_cdl_ident(&child.name));
    }
    Ok(())
}

fn write_attr_section_header(is_root: bool, indent: &str, out: &mut String) {
    if is_root {
        let _ = writeln!(out, "{indent}// global attributes:");
    } else {
        let _ = writeln!(out, "{indent}// group attributes:");
    }
}

fn format_dim_list(dimensions: &[String]) -> String {
    if dimensions.is_empty() {
        String::new()
    } else {
        let names: Vec<String> = dimensions.iter().map(|d| format_cdl_ident(d)).collect();
        format!("({})", names.join(", "))
    }
}

fn write_summary_dimensions(dims: &[WasmDimension], indent: &str, inner: &str, out: &mut String) {
    if dims.is_empty() {
        return;
    }
    let _ = writeln!(out, "{indent}dimensions:");
    for dim in dims {
        write_dim_line(&dim.name, dim.size, dim.is_unlimited, inner, out);
    }
}

fn write_nc_dimensions(dims: &[NcDimension], indent: &str, inner: &str, out: &mut String) {
    if dims.is_empty() {
        return;
    }
    let _ = writeln!(out, "{indent}dimensions:");
    for dim in dims {
        write_dim_line(&dim.name, dim.size, dim.is_unlimited, inner, out);
    }
}

fn write_dim_line(name: &str, size: u64, is_unlimited: bool, inner: &str, out: &mut String) {
    if is_unlimited {
        let _ = writeln!(
            out,
            "{inner}{} = UNLIMITED ; // ({size} currently)",
            format_cdl_ident(name)
        );
    } else {
        let _ = writeln!(out, "{inner}{} = {size} ;", format_cdl_ident(name));
    }
}

fn nc_format_kind_name(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "classic",
        NcFormat::Offset64 => "64-bit offset",
        NcFormat::Cdf5 => "cdf5",
        NcFormat::Nc4 => "netCDF-4",
        NcFormat::Nc4Classic => "netCDF-4 classic model",
    }
}

fn cdl_format_name(label: &str) -> &str {
    match label {
        "classic" => "classic",
        "cdf2" => "64-bit offset",
        "cdf5" => "cdf5",
        "netcdf4" => "netCDF-4",
        "netcdf4_classic" => "netCDF-4 classic model",
        other => other,
    }
}

fn summary_type_name(dtype: &str) -> &str {
    match dtype {
        "i8" => "byte",
        "u8" => "ubyte",
        "char" => "char",
        "i16" => "short",
        "u16" => "ushort",
        "i32" => "int",
        "u32" => "uint",
        "i64" => "int64",
        "u64" => "uint64",
        "f32" => "float",
        "f64" => "double",
        "string" => "string",
        other => other,
    }
}

#[derive(Default)]
struct TypeRegistry {
    declarations: Vec<(String, NcType)>,
    by_key: BTreeMap<String, String>,
    next_id: usize,
}

impl TypeRegistry {
    fn collect_from_group(&mut self, group: &NcGroup) {
        for var in &group.variables {
            self.register_type(&var.dtype, &var.name);
        }
        for attr in &group.attributes {
            if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                self.register_type(dtype, &attr.name);
            }
        }
        for var in &group.variables {
            for attr in &var.attributes {
                if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                    self.register_type(dtype, &attr.name);
                }
            }
        }
    }

    fn register_type(&mut self, dtype: &NcType, hint: &str) -> String {
        match dtype {
            NcType::Byte => "byte".to_string(),
            NcType::Char => "char".to_string(),
            NcType::Short => "short".to_string(),
            NcType::Int => "int".to_string(),
            NcType::Float => "float".to_string(),
            NcType::Double => "double".to_string(),
            NcType::UByte => "ubyte".to_string(),
            NcType::UShort => "ushort".to_string(),
            NcType::UInt => "uint".to_string(),
            NcType::Int64 => "int64".to_string(),
            NcType::UInt64 => "uint64".to_string(),
            NcType::String => "string".to_string(),
            NcType::Array { base, .. } => self.register_type(base, hint),
            NcType::Enum { base, .. } => {
                let _ = self.register_type(base, hint);
                self.assign_named(dtype, &format!("{hint}_enum"))
            }
            NcType::Compound { fields, .. } => {
                for field in fields {
                    let _ = self.register_type(&field.dtype, &field.name);
                }
                self.assign_named(dtype, &format!("{hint}_t"))
            }
            NcType::VLen { base } => {
                let _ = self.register_type(base, hint);
                self.assign_named(dtype, &format!("{hint}_vlen"))
            }
            NcType::Opaque { .. } => self.assign_named(dtype, &format!("{hint}_opaque")),
        }
    }

    fn type_name(&self, dtype: &NcType) -> String {
        match dtype {
            NcType::Byte => "byte".to_string(),
            NcType::Char => "char".to_string(),
            NcType::Short => "short".to_string(),
            NcType::Int => "int".to_string(),
            NcType::Float => "float".to_string(),
            NcType::Double => "double".to_string(),
            NcType::UByte => "ubyte".to_string(),
            NcType::UShort => "ushort".to_string(),
            NcType::UInt => "uint".to_string(),
            NcType::Int64 => "int64".to_string(),
            NcType::UInt64 => "uint64".to_string(),
            NcType::String => "string".to_string(),
            NcType::Array { base, .. } => self.type_name(base),
            other => self
                .by_key
                .get(&format!("{other:?}"))
                .cloned()
                .unwrap_or_else(|| "unknown".to_string()),
        }
    }

    fn assign_named(&mut self, dtype: &NcType, preferred: &str) -> String {
        let key = format!("{dtype:?}");
        if let Some(existing) = self.by_key.get(&key) {
            return existing.clone();
        }
        let base_name = sanitize_ident(preferred);
        let candidate = if self.by_key.values().any(|n| n == &base_name) {
            loop {
                self.next_id += 1;
                let next = format!("{base_name}_{}", self.next_id);
                if !self.by_key.values().any(|n| n == &next) {
                    break next;
                }
            }
        } else {
            base_name
        };
        self.by_key.insert(key, candidate.clone());
        self.declarations.push((candidate.clone(), dtype.clone()));
        candidate
    }
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for (idx, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' || (idx > 0 && ch == '-') {
            out.push(if ch == '-' { '_' } else { ch });
        } else {
            out.push('_');
        }
    }
    if out.is_empty()
        || out
            .chars()
            .next()
            .is_some_and(|c| !c.is_ascii_alphabetic() && c != '_')
    {
        out.insert(0, 't');
    }
    out
}

fn write_types_section(registry: &TypeRegistry, indent: &str, inner: &str, out: &mut String) {
    if registry.declarations.is_empty() {
        return;
    }
    let _ = writeln!(out, "{indent}types:");
    for (name, dtype) in &registry.declarations {
        let qname = format_cdl_ident(name);
        match dtype {
            NcType::Enum { base, members } => {
                let pairs: Vec<String> = members
                    .iter()
                    .map(|m| {
                        format!(
                            "{} = {}",
                            format_cdl_ident(&m.name),
                            format_int_value(m.value)
                        )
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "{inner}{} enum {qname} {{{}}} ;",
                    registry.type_name(base),
                    pairs.join(", ")
                );
            }
            NcType::Compound { fields, .. } => {
                let _ = writeln!(out, "{inner}compound {qname} {{");
                for field in fields {
                    let (base_name, suffix) = match &field.dtype {
                        NcType::Array { base, dims } => {
                            let dim_str = dims
                                .iter()
                                .map(u64::to_string)
                                .collect::<Vec<_>>()
                                .join(", ");
                            (registry.type_name(base), format!("({dim_str})"))
                        }
                        other => (registry.type_name(other), String::new()),
                    };
                    let _ = writeln!(
                        out,
                        "{inner}  {base_name} {}{suffix} ;",
                        format_cdl_ident(&field.name)
                    );
                }
                let _ = writeln!(out, "{inner}}} ; // {qname}");
            }
            NcType::VLen { base } => {
                let _ = writeln!(out, "{inner}{}(*) {qname} ;", registry.type_name(base));
            }
            NcType::Opaque { size, .. } => {
                let _ = writeln!(out, "{inner}opaque({size}) {qname} ;");
            }
            _ => {}
        }
    }
}

fn is_plain_cdl_ident_char(idx: usize, ch: char) -> bool {
    if idx == 0 {
        ch.is_ascii_alphabetic() || ch == '_'
    } else {
        ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' || ch == '+'
    }
}

fn is_reserved_cdl_keyword(name: &str) -> bool {
    name.eq_ignore_ascii_case("UNLIMITED")
        || matches!(
            name,
            "netcdf"
                | "types"
                | "dimensions"
                | "variables"
                | "data"
                | "group"
                | "enum"
                | "compound"
                | "opaque"
        )
}

pub(crate) fn format_cdl_ident(name: &str) -> String {
    let is_keyword = is_reserved_cdl_keyword(name);
    let needs_escape = name.is_empty()
        || is_keyword
        || name
            .chars()
            .enumerate()
            .any(|(idx, ch)| !is_plain_cdl_ident_char(idx, ch));
    if !needs_escape {
        return name.to_string();
    }
    let mut out = String::with_capacity(name.len() + 4);
    for (idx, ch) in name.chars().enumerate() {
        if (idx == 0 && is_keyword) || !is_plain_cdl_ident_char(idx, ch) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn cdl_escape(b: u8) -> Option<&'static str> {
    match b {
        b'"' => Some("\\\""),
        b'\\' => Some("\\\\"),
        b'\n' => Some("\\n"),
        b'\r' => Some("\\r"),
        b'\t' => Some("\\t"),
        0x08 => Some("\\b"),
        0x0c => Some("\\f"),
        _ => None,
    }
}

pub(crate) fn format_cdl_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        let code = ch as u32;
        if code < 0x80 {
            if let Some(esc) = cdl_escape(ch as u8) {
                out.push_str(esc);
                continue;
            }
        }
        if code < 0x20 || code == 0x7f {
            let _ = write!(out, "\\{:03o}", code);
        } else {
            out.push(ch);
        }
    }
    out.push('"');
    out
}

fn format_cdl_char_bytes(row: &[u8]) -> String {
    let trimmed = match row.iter().position(|&b| b == 0) {
        Some(idx) => &row[..idx],
        None => row,
    };
    if let Ok(valid) = std::str::from_utf8(trimmed) {
        return format_cdl_string(valid);
    }
    let mut out = String::with_capacity(trimmed.len() * 4 + 2);
    out.push('"');
    for &b in trimmed {
        if let Some(esc) = cdl_escape(b) {
            out.push_str(esc);
        } else if (0x20..=0x7e).contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "\\{b:03o}");
        }
    }
    out.push('"');
    out
}

fn format_f32_cdl(v: f32, precision: Option<usize>) -> String {
    if v.is_nan() {
        return "NaNf".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-Infinityf".to_string()
        } else {
            "Infinityf".to_string()
        };
    }
    let body = match precision {
        Some(p) => format_sig_digits(f64::from(v), p.max(1)),
        None => format!("{v}"),
    };
    if body.contains('.') || body.contains('e') || body.contains('E') {
        format!("{body}f")
    } else {
        format!("{body}.f")
    }
}

fn format_f64_cdl(v: f64, precision: Option<usize>) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    let body = match precision {
        Some(p) => format_sig_digits(v, p.max(1)),
        None => format!("{v}"),
    };
    if body.contains('.') || body.contains('e') || body.contains('E') {
        body
    } else {
        format!("{body}.")
    }
}

fn format_sig_digits(v: f64, sig: usize) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let abs = v.abs();
    let exp = abs.log10().floor() as i32;
    let use_sci = exp < -4 || exp >= i32::try_from(sig).unwrap_or(i32::MAX);
    if use_sci {
        let prec = sig.saturating_sub(1);
        let raw = format!("{v:.prec$e}");
        if let Some((mantissa, exponent)) = raw.split_once('e') {
            let trimmed = trim_fraction_zeros(mantissa);
            let exp_val: i32 = exponent.parse().unwrap_or(0);
            format!("{trimmed}e{exp_val:+03}")
        } else {
            raw
        }
    } else {
        let frac = i32::try_from(sig).unwrap_or(15) - 1 - exp;
        let decimals = usize::try_from(frac.max(0)).unwrap_or(0);
        let raw = format!("{v:.decimals$}");
        trim_fraction_zeros(&raw)
    }
}

fn trim_fraction_zeros(s: &str) -> String {
    if let Some((int_part, frac_part)) = s.split_once('.') {
        let trimmed = frac_part.trim_end_matches('0');
        if trimmed.is_empty() {
            int_part.to_string()
        } else {
            format!("{int_part}.{trimmed}")
        }
    } else {
        s.to_string()
    }
}

fn format_int_value(val: NcIntegerValue) -> String {
    match val {
        NcIntegerValue::I8(v) => v.to_string(),
        NcIntegerValue::U8(v) => v.to_string(),
        NcIntegerValue::I16(v) => v.to_string(),
        NcIntegerValue::U16(v) => v.to_string(),
        NcIntegerValue::I32(v) => v.to_string(),
        NcIntegerValue::U32(v) => v.to_string(),
        NcIntegerValue::I64(v) => v.to_string(),
        NcIntegerValue::U64(v) => v.to_string(),
    }
}

fn join_mapped<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    items.iter().map(&mut f).collect::<Vec<_>>().join(", ")
}

fn format_wasm_attr_value(val: &WasmAttrValue, precision: Option<(usize, usize)>) -> String {
    let f64_p = precision.map(|(_, d)| d);
    match val {
        WasmAttrValue::Text(s) => format_cdl_string(s),
        WasmAttrValue::StringArray(v) => join_mapped(v, |s| format_cdl_string(s)),
        WasmAttrValue::IntArray(v) => join_mapped(v, |x| x.to_string()),
        WasmAttrValue::UintArray(v) => join_mapped(v, |x| format!("{x}U")),
        WasmAttrValue::FloatArray(v) => join_mapped(v, |x| match x {
            Some(f) => format_f64_cdl(*f, f64_p),
            None => "NaN".to_string(),
        }),
        WasmAttrValue::UserDefined { dtype, count } => {
            format_cdl_string(&format!("<{dtype}[{count}]>"))
        }
    }
}

fn format_nc_attr_value(val: &NcAttrValue, precision: Option<(usize, usize)>) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match val {
        NcAttrValue::Bytes(v) => join_mapped(v, |&x| format!("{x}b")),
        NcAttrValue::Chars(s) => format_cdl_string(s),
        NcAttrValue::Shorts(v) => join_mapped(v, |&x| format!("{x}s")),
        NcAttrValue::Ints(v) => join_mapped(v, |&x| x.to_string()),
        NcAttrValue::Floats(v) => join_mapped(v, |&x| format_f32_cdl(x, f32_p)),
        NcAttrValue::Doubles(v) => join_mapped(v, |&x| format_f64_cdl(x, f64_p)),
        NcAttrValue::UBytes(v) => join_mapped(v, |&x| format!("{x}UB")),
        NcAttrValue::UShorts(v) => join_mapped(v, |&x| format!("{x}US")),
        NcAttrValue::UInts(v) => join_mapped(v, |&x| format!("{x}U")),
        NcAttrValue::Int64s(v) => join_mapped(v, |&x| format!("{x}LL")),
        NcAttrValue::UInt64s(v) => join_mapped(v, |&x| format!("{x}ULL")),
        NcAttrValue::Strings(v) => join_mapped(v, |s| format_cdl_string(s)),
        NcAttrValue::UserDefined { dtype, values } => {
            join_mapped(values, |v| format_nc_value_cdl(v, dtype, precision))
        }
    }
}

fn format_nc_value_cdl(val: &NcValue, dtype: &NcType, precision: Option<(usize, usize)>) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match val {
        NcValue::Byte(v) => format!("{v}b"),
        NcValue::UByte(v) => format!("{v}UB"),
        NcValue::Char(v) => format!("'{}'", *v as char),
        NcValue::Short(v) => format!("{v}s"),
        NcValue::UShort(v) => format!("{v}US"),
        NcValue::Int(v) => v.to_string(),
        NcValue::UInt(v) => format!("{v}U"),
        NcValue::Int64(v) => format!("{v}LL"),
        NcValue::UInt64(v) => format!("{v}ULL"),
        NcValue::Float(v) => format_f32_cdl(*v, f32_p),
        NcValue::Double(v) => format_f64_cdl(*v, f64_p),
        NcValue::String(s) => format_cdl_string(s),
        NcValue::Enum(ev) => {
            if let Some(name) = &ev.member {
                format_cdl_ident(name)
            } else if let NcType::Enum { members, .. } = dtype {
                members
                    .iter()
                    .find(|m| m.value == ev.value)
                    .map(|m| format_cdl_ident(&m.name))
                    .unwrap_or_else(|| format_int_value(ev.value))
            } else {
                format_int_value(ev.value)
            }
        }
        NcValue::Opaque(bytes) => {
            let mut out = String::with_capacity(2 + bytes.len() * 2);
            out.push_str("0X");
            for &b in bytes {
                let _ = write!(out, "{b:02X}");
            }
            out
        }
        NcValue::Compound(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|f| {
                    let fty = match dtype {
                        NcType::Compound { fields: defs, .. } => defs
                            .iter()
                            .find(|d| d.name == f.name)
                            .map(|d| &d.dtype)
                            .unwrap_or(dtype),
                        _ => dtype,
                    };
                    format_nc_value_cdl(&f.value, fty, precision)
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        NcValue::Array(arr) => {
            let bty = match dtype {
                NcType::Array { base, .. } => base.as_ref(),
                _ => dtype,
            };
            format!(
                "{{{}}}",
                join_mapped(&arr.values, |v| format_nc_value_cdl(v, bty, precision))
            )
        }
        NcValue::VLen(items) => {
            let bty = match dtype {
                NcType::VLen { base } => base.as_ref(),
                _ => dtype,
            };
            format!(
                "{{{}}}",
                join_mapped(items, |v| format_nc_value_cdl(v, bty, precision))
            )
        }
    }
}

fn special_var_attrs(
    info: &NcVariableStorageInfo,
    is_nc4: bool,
) -> Vec<(&'static str, NcAttrValue)> {
    let mut attrs = Vec::new();
    let storage = match info.layout {
        NcStorageLayout::Contiguous => "contiguous",
        NcStorageLayout::Chunked => "chunked",
        NcStorageLayout::Compact => "compact",
        NcStorageLayout::External => "external",
    };
    if is_nc4 {
        attrs.push(("_Storage", NcAttrValue::Chars(storage.to_string())));
        if let Some(chunks) = &info.chunk_shape {
            let chunk_vals: Vec<i64> = chunks
                .iter()
                .map(|&c| i64::try_from(c).unwrap_or(i64::MAX))
                .collect();
            if chunk_vals.iter().all(|&c| i32::try_from(c).is_ok()) {
                attrs.push((
                    "_ChunkSizes",
                    NcAttrValue::Ints(
                        chunk_vals
                            .into_iter()
                            .map(|c| i32::try_from(c).unwrap_or(i32::MAX))
                            .collect(),
                    ),
                ));
            } else {
                attrs.push(("_ChunkSizes", NcAttrValue::Int64s(chunk_vals)));
            }
        }
        if let Some(level) = info.deflate_level {
            attrs.push((
                "_DeflateLevel",
                NcAttrValue::Ints(vec![i32::try_from(level).unwrap_or(0)]),
            ));
        }
        if info.shuffle {
            attrs.push(("_Shuffle", NcAttrValue::Chars("true".to_string())));
        }
        if info.fletcher32 {
            attrs.push(("_Fletcher32", NcAttrValue::Chars("true".to_string())));
        }
        if info.no_fill {
            attrs.push(("_NoFill", NcAttrValue::Chars("true".to_string())));
        }
    }
    if let Some(bo) = info.endianness {
        let label = match bo {
            NcByteOrder::Little => "little",
            NcByteOrder::Big => "big",
        };
        attrs.push(("_Endianness", NcAttrValue::Chars(label.to_string())));
    }
    attrs
}

fn value_is_fill_i128(val: i128, var: &NcVariable, default_fill: Option<i128>) -> bool {
    match var.attribute("_FillValue").map(|a| &a.value) {
        Some(NcAttrValue::Bytes(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UBytes(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Shorts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UShorts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Ints(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Int64s(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInt64s(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        None => default_fill.is_some_and(|df| val == df && !matches!(var.dtype, NcType::Byte)),
        _ => false,
    }
}

fn default_fill_i128(dtype: &NcType) -> Option<i128> {
    match dtype {
        NcType::Byte => Some(i128::from(NC_FILL_BYTE)),
        NcType::Short => Some(i128::from(NC_FILL_SHORT)),
        NcType::Int => Some(i128::from(NC_FILL_INT)),
        NcType::UByte => Some(i128::from(NC_FILL_UBYTE)),
        NcType::UShort => Some(i128::from(NC_FILL_USHORT)),
        NcType::UInt => Some(i128::from(NC_FILL_UINT)),
        NcType::Int64 => Some(i128::from(NC_FILL_INT64)),
        NcType::UInt64 => Some(i128::from(NC_FILL_UINT64)),
        _ => None,
    }
}

fn value_is_fill_f32(val: f32, var: &NcVariable) -> bool {
    let target = var
        .attribute("_FillValue")
        .and_then(|a| match &a.value {
            NcAttrValue::Floats(v) => v.first().copied(),
            _ => None,
        })
        .unwrap_or(NC_FILL_FLOAT);
    !target.is_nan() && val.to_bits() == target.to_bits()
}

fn value_is_fill_f64(val: f64, var: &NcVariable) -> bool {
    let target = var
        .attribute("_FillValue")
        .and_then(|a| match &a.value {
            NcAttrValue::Doubles(v) => v.first().copied(),
            _ => None,
        })
        .unwrap_or(NC_FILL_DOUBLE);
    !target.is_nan() && val.to_bits() == target.to_bits()
}

fn write_int_tokens<T: Copy>(
    values: impl IntoIterator<Item = T>,
    var: &NcVariable,
    default_fill: Option<i128>,
    to_i128: impl Fn(T) -> i128,
    suffix: &str,
) -> Vec<String> {
    values
        .into_iter()
        .map(|v| {
            let wide = to_i128(v);
            if value_is_fill_i128(wide, var, default_fill) {
                "_".to_string()
            } else {
                format!("{wide}{suffix}")
            }
        })
        .collect()
}

fn write_variable_data_cdl(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    indent: &str,
    options: &WasmCdlOptions,
    out: &mut String,
) -> Result<()> {
    let qname = format_cdl_ident(&var.name);
    let shape = var.shape();
    if shape.contains(&0) {
        let _ = writeln!(out, "{indent}{qname} = ;");
        return Ok(());
    }
    let default_fill = default_fill_i128(&var.dtype);
    let f32_p = options.precision.map(|(f, _)| f);
    let f64_p = options.precision.map(|(_, d)| d);
    let tokens: Vec<String> = match &var.dtype {
        NcType::Byte => write_int_tokens(
            file.read_variable::<i8>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "b",
        ),
        NcType::UByte => write_int_tokens(
            file.read_variable::<u8>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "UB",
        ),
        NcType::Short => write_int_tokens(
            file.read_variable::<i16>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "s",
        ),
        NcType::UShort => write_int_tokens(
            file.read_variable::<u16>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "US",
        ),
        NcType::Int => write_int_tokens(
            file.read_variable::<i32>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "",
        ),
        NcType::UInt => write_int_tokens(
            file.read_variable::<u32>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "U",
        ),
        NcType::Int64 => write_int_tokens(
            file.read_variable::<i64>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "LL",
        ),
        NcType::UInt64 => write_int_tokens(
            file.read_variable::<u64>(var_path)
                .map_err(WasmError::from_netcdf)?,
            var,
            default_fill,
            i128::from,
            "ULL",
        ),
        NcType::Float => file
            .read_variable::<f32>(var_path)
            .map_err(WasmError::from_netcdf)?
            .into_iter()
            .map(|v| {
                if value_is_fill_f32(v, var) {
                    "_".to_string()
                } else {
                    format_f32_cdl(v, f32_p)
                }
            })
            .collect(),
        NcType::Double => file
            .read_variable::<f64>(var_path)
            .map_err(WasmError::from_netcdf)?
            .into_iter()
            .map(|v| {
                if value_is_fill_f64(v, var) {
                    "_".to_string()
                } else {
                    format_f64_cdl(v, f64_p)
                }
            })
            .collect(),
        NcType::Char => {
            let arr = file
                .read_char_bytes(var_path)
                .map_err(WasmError::from_netcdf)?;
            let row_len = arr.shape().last().copied().unwrap_or(1).max(1);
            let raw: Vec<u8> = arr.into_iter().collect();
            raw.chunks(row_len).map(format_cdl_char_bytes).collect()
        }
        NcType::String => file
            .read_variable_as_strings(var_path)
            .map_err(WasmError::from_netcdf)?
            .into_iter()
            .map(|s| format_cdl_string(&s))
            .collect(),
        _ => file
            .read_variable_user_defined(var_path)
            .map_err(WasmError::from_netcdf)?
            .into_iter()
            .map(|v| format_nc_value_cdl(&v, &var.dtype, options.precision))
            .collect(),
    };
    let _ = writeln!(out, "{indent}{qname} = {} ;", tokens.join(", "));
    Ok(())
}
