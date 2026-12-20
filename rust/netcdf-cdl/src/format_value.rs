//! Shared literal formatting, escaping, type naming, and streaming value reading
//! reused across CDL, NcML, and JSON emitters.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use netcdf_core::{
    checked_shape_elements, NcAttrValue, NcDimension, NcEnumMember, NcGroup, NcIntegerValue,
    NcSliceInfo, NcSliceInfoElem, NcType, NcValue, NcVariable, NC_FILL_BYTE, NC_FILL_CHAR,
    NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_reader::{NcByteOrder, NcFile, NcStorageLayout, NcVariableStorageInfo};

use crate::{CdlError, DumpOptions, Result};

/// Maximum elements fetched per slice when streaming large variables.
const STREAM_BATCH_ELEMENTS: u64 = 4096;

/// Resolved named user-defined type table for a group scope.
#[derive(Debug, Default)]
pub(crate) struct TypeRegistry {
    /// Ordered declarations emitted under `types:`.
    pub(crate) declarations: Vec<(String, NcType)>,
    /// Lookup from structural type key to assigned CDL name.
    by_key: BTreeMap<String, String>,
    next_id: usize,
}

impl TypeRegistry {
    pub(crate) fn collect_from_group(&mut self, group: &NcGroup) {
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

    pub(crate) fn register_type(&mut self, dtype: &NcType, hint: &str) -> String {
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

    pub(crate) fn type_name(&self, dtype: &NcType) -> String {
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
                .get(&type_structural_key(other))
                .cloned()
                .unwrap_or_else(|| "unknown".to_string()),
        }
    }

    fn assign_named(&mut self, dtype: &NcType, preferred: &str) -> String {
        let key = type_structural_key(dtype);
        if let Some(existing) = self.by_key.get(&key) {
            return existing.clone();
        }
        let base_name = sanitize_ident_fallback(preferred);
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

fn sanitize_ident_fallback(raw: &str) -> String {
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

fn type_structural_key(dtype: &NcType) -> String {
    format!("{dtype:?}")
}

/// Format a CDL identifier, escaping characters outside plain ASCII identifiers.
pub(crate) fn format_cdl_ident(name: &str) -> String {
    let mut needs_escape = name.is_empty();
    for (idx, ch) in name.chars().enumerate() {
        let ok = if idx == 0 {
            ch.is_ascii_alphabetic() || ch == '_'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' || ch == '+'
        };
        if !ok {
            needs_escape = true;
            break;
        }
    }
    if !needs_escape && !is_reserved_cdl_keyword(name) {
        return name.to_string();
    }
    let mut out = String::with_capacity(name.len() + 4);
    for ch in name.chars() {
        if matches!(
            ch,
            ' ' | '/' | ':' | ';' | ',' | '(' | ')' | '{' | '}' | '=' | '\\' | '"' | '\''
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn is_reserved_cdl_keyword(name: &str) -> bool {
    matches!(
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
            | "UNLIMITED"
    )
}

/// Escape a string as a double-quoted CDL literal.
pub(crate) fn format_cdl_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                let _ = write!(out, "\\{:03o}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Escape XML text or attribute values safely.
pub(crate) fn escape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
}

/// Escape a string as a strict RFC 8259 JSON string literal.
pub(crate) fn format_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format an `f32` value for CDL output honoring optional `-p` precision.
pub(crate) fn format_f32_cdl(v: f32, precision: Option<usize>) -> String {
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
        Some(p) => format_sig_digits_f64(f64::from(v), p.max(1)),
        None => format!("{v}"),
    };
    if body.contains('.') || body.contains('e') || body.contains('E') {
        format!("{body}f")
    } else {
        format!("{body}.f")
    }
}

/// Format an `f64` value for CDL output honoring optional `-p` precision.
pub(crate) fn format_f64_cdl(v: f64, precision: Option<usize>, include_suffix: bool) -> String {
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
        Some(p) => format_sig_digits_f64(v, p.max(1)),
        None => format!("{v}"),
    };
    if include_suffix {
        format!("{body}d")
    } else if body.contains('.') || body.contains('e') || body.contains('E') {
        body
    } else {
        format!("{body}.")
    }
}

/// Format a floating-point value with `sig` significant digits (like `%.*g`).
fn format_sig_digits_f64(v: f64, sig: usize) -> String {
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

/// Format a float as plain text for NcML `<values>` / `<attribute>`.
pub(crate) fn format_f64_plain(v: f64, precision: Option<usize>) -> String {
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
    match precision {
        Some(p) => format_sig_digits_f64(v, p.max(1)),
        None => format!("{v}"),
    }
}

/// Format a float as a valid RFC 8259 JSON token (non-finite values quoted as strings).
pub(crate) fn format_f64_json(v: f64, precision: Option<usize>) -> String {
    if v.is_nan() {
        "\"NaN\"".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "\"-Infinity\"".to_string()
        } else {
            "\"Infinity\"".to_string()
        }
    } else {
        format_f64_plain(v, precision)
    }
}

/// Format an integer enum value as decimal string.
pub(crate) fn format_int_value(val: NcIntegerValue) -> String {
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

/// Format an enum member list lookup.
pub(crate) fn enum_member_name(members: &[NcEnumMember], value: NcIntegerValue) -> Option<&str> {
    members
        .iter()
        .find(|m| m.value == value)
        .map(|m| m.name.as_str())
}

/// Format an opaque byte slice as `0X...`.
pub(crate) fn format_opaque_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 + bytes.len() * 2);
    out.push_str("0X");
    for &b in bytes {
        let _ = write!(out, "{b:02X}");
    }
    out
}

/// Format a dynamic [`NcValue`] into CDL literal syntax.
pub(crate) fn format_nc_value_cdl(
    val: &NcValue,
    dtype: &NcType,
    precision: Option<(usize, usize)>,
) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match val {
        NcValue::Byte(v) => format!("{v}b"),
        NcValue::UByte(v) => format!("{v}UB"),
        NcValue::Char(v) => format!("'{}'", escape_char_byte(*v)),
        NcValue::Short(v) => format!("{v}s"),
        NcValue::UShort(v) => format!("{v}US"),
        NcValue::Int(v) => v.to_string(),
        NcValue::UInt(v) => format!("{v}U"),
        NcValue::Int64(v) => format!("{v}LL"),
        NcValue::UInt64(v) => format!("{v}ULL"),
        NcValue::Float(v) => format_f32_cdl(*v, f32_p),
        NcValue::Double(v) => format_f64_cdl(*v, f64_p, false),
        NcValue::String(s) => format_cdl_string(s),
        NcValue::Enum(ev) => {
            if let Some(name) = &ev.member {
                format_cdl_ident(name)
            } else if let NcType::Enum { members, .. } = dtype {
                enum_member_name(members, ev.value)
                    .map(format_cdl_ident)
                    .unwrap_or_else(|| format_int_value(ev.value))
            } else {
                format_int_value(ev.value)
            }
        }
        NcValue::Opaque(bytes) => format_opaque_hex(bytes),
        NcValue::Compound(fields) => {
            let mut out = String::from("{");
            for (idx, field) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                let field_ty = match dtype {
                    NcType::Compound { fields: defs, .. } => defs
                        .iter()
                        .find(|d| d.name == field.name)
                        .map(|d| &d.dtype)
                        .unwrap_or(dtype),
                    _ => dtype,
                };
                out.push_str(&format_nc_value_cdl(&field.value, field_ty, precision));
            }
            out.push('}');
            out
        }
        NcValue::Array(arr) => {
            let base_ty = match dtype {
                NcType::Array { base, .. } => base.as_ref(),
                _ => dtype,
            };
            let parts: Vec<String> = arr
                .values
                .iter()
                .map(|item| format_nc_value_cdl(item, base_ty, precision))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        NcValue::VLen(items) => {
            let base_ty = match dtype {
                NcType::VLen { base } => base.as_ref(),
                _ => dtype,
            };
            let mut out = String::from("{");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_nc_value_cdl(item, base_ty, precision));
            }
            out.push('}');
            out
        }
    }
}

/// Format a dynamic [`NcValue`] into valid JSON.
pub(crate) fn format_nc_value_json(val: &NcValue, precision: Option<(usize, usize)>) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match val {
        NcValue::Byte(v) => v.to_string(),
        NcValue::UByte(v) => v.to_string(),
        NcValue::Char(v) => format_json_string(&String::from_utf8_lossy(&[*v])),
        NcValue::Short(v) => v.to_string(),
        NcValue::UShort(v) => v.to_string(),
        NcValue::Int(v) => v.to_string(),
        NcValue::UInt(v) => v.to_string(),
        NcValue::Int64(v) => v.to_string(),
        NcValue::UInt64(v) => v.to_string(),
        NcValue::Float(v) => format_f64_json(f64::from(*v), f32_p),
        NcValue::Double(v) => format_f64_json(*v, f64_p),
        NcValue::String(s) => format_json_string(s),
        NcValue::Enum(ev) => match &ev.member {
            Some(name) => format_json_string(name),
            None => format_int_value(ev.value),
        },
        NcValue::Opaque(bytes) => format_json_string(&format_opaque_hex(bytes)),
        NcValue::Compound(fields) => {
            let mut out = String::from("{");
            for (idx, field) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_json_string(&field.name));
                out.push_str(": ");
                out.push_str(&format_nc_value_json(&field.value, precision));
            }
            out.push('}');
            out
        }
        NcValue::Array(arr) => {
            let mut out = String::from("[");
            for (idx, item) in arr.values.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_nc_value_json(item, precision));
            }
            out.push(']');
            out
        }
        NcValue::VLen(items) => {
            let mut out = String::from("[");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_nc_value_json(item, precision));
            }
            out.push(']');
            out
        }
    }
}

fn escape_char_byte(b: u8) -> String {
    match b {
        b'\'' => "\\'".to_string(),
        b'\\' => "\\\\".to_string(),
        b'\n' => "\\n".to_string(),
        b'\r' => "\\r".to_string(),
        b'\t' => "\\t".to_string(),
        b'\0' => "\\0".to_string(),
        0x20..=0x7e => (b as char).to_string(),
        other => format!("\\{other:03o}"),
    }
}

/// Format an [`NcAttrValue`] into a CDL literal list.
pub(crate) fn format_attr_value_cdl(
    value: &NcAttrValue,
    precision: Option<(usize, usize)>,
) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match value {
        NcAttrValue::Bytes(v) => join_mapped(v, |&x| format!("{x}b")),
        NcAttrValue::Chars(s) => format_cdl_string(s),
        NcAttrValue::Shorts(v) => join_mapped(v, |&x| format!("{x}s")),
        NcAttrValue::Ints(v) => join_mapped(v, |&x| x.to_string()),
        NcAttrValue::Floats(v) => join_mapped(v, |&x| format_f32_cdl(x, f32_p)),
        NcAttrValue::Doubles(v) => join_mapped(v, |&x| format_f64_cdl(x, f64_p, false)),
        NcAttrValue::UBytes(v) => join_mapped(v, |&x| format!("{x}UB")),
        NcAttrValue::UShorts(v) => join_mapped(v, |&x| format!("{x}US")),
        NcAttrValue::UInts(v) => join_mapped(v, |&x| format!("{x}U")),
        NcAttrValue::Int64s(v) => join_mapped(v, |&x| format!("{x}LL")),
        NcAttrValue::UInt64s(v) => join_mapped(v, |&x| format!("{x}ULL")),
        NcAttrValue::Strings(v) => join_mapped(v, |s| format_cdl_string(s)),
        NcAttrValue::UserDefined { dtype, values } => {
            join_mapped(values, |val| format_nc_value_cdl(val, dtype, precision))
        }
    }
}

/// Format an [`NcAttrValue`] as a JSON value literal.
pub(crate) fn format_attr_value_json(
    value: &NcAttrValue,
    precision: Option<(usize, usize)>,
) -> String {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    match value {
        NcAttrValue::Chars(s) => format_json_string(s),
        NcAttrValue::Strings(v) if v.len() == 1 => format_json_string(&v[0]),
        NcAttrValue::Strings(v) => format_json_array(v, |s| format_json_string(s)),
        NcAttrValue::Bytes(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::UBytes(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::Shorts(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::UShorts(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::Ints(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::UInts(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::Int64s(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::UInt64s(v) => format_json_scalar_or_array(v, |&x| x.to_string()),
        NcAttrValue::Floats(v) => {
            format_json_scalar_or_array(v, |&x| format_f64_json(f64::from(x), f32_p))
        }
        NcAttrValue::Doubles(v) => format_json_scalar_or_array(v, |&x| format_f64_json(x, f64_p)),
        NcAttrValue::UserDefined { values, .. } => {
            format_json_scalar_or_array(values, |val| format_nc_value_json(val, precision))
        }
    }
}

pub(crate) fn attr_type_label(value: &NcAttrValue) -> &'static str {
    match value {
        NcAttrValue::Bytes(_) => "byte",
        NcAttrValue::Chars(_) => "char",
        NcAttrValue::Shorts(_) => "short",
        NcAttrValue::Ints(_) => "int",
        NcAttrValue::Floats(_) => "float",
        NcAttrValue::Doubles(_) => "double",
        NcAttrValue::UBytes(_) => "ubyte",
        NcAttrValue::UShorts(_) => "ushort",
        NcAttrValue::UInts(_) => "uint",
        NcAttrValue::Int64s(_) => "int64",
        NcAttrValue::UInt64s(_) => "uint64",
        NcAttrValue::Strings(_) => "string",
        NcAttrValue::UserDefined { dtype, .. } => match dtype {
            NcType::Enum { .. } => "enum",
            NcType::Compound { .. } => "compound",
            NcType::Opaque { .. } => "opaque",
            NcType::VLen { .. } => "vlen",
            _ => "user_defined",
        },
    }
}

/// Convert storage metadata into `ncdump -s` virtual `(name, value)` pairs.
pub(crate) fn special_var_attrs(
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
            let all_fit_i32 = chunk_vals.iter().all(|&c| i32::try_from(c).is_ok());
            if all_fit_i32 {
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

/// Qualify a group child path under `parent`.
pub(crate) fn join_path(parent: &str, child: &str) -> String {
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

/// Determine whether a variable should appear in the output given `-v`.
pub(crate) fn include_variable(var_path: &str, var_name: &str, options: &DumpOptions) -> bool {
    let Some(list) = &options.variables else {
        return true;
    };
    list.iter().any(|sel| {
        let trimmed = sel.trim_matches('/');
        trimmed == var_path || trimmed == var_name
    })
}

/// Determine whether a variable's data values should be emitted.
pub(crate) fn include_variable_data(
    var: &NcVariable,
    var_path: &str,
    options: &DumpOptions,
) -> bool {
    if options.header_only {
        return false;
    }
    if let Some(list) = &options.variables {
        return list.iter().any(|sel| {
            let trimmed = sel.trim_matches('/');
            trimmed == var_path || trimmed == var.name
        });
    }
    if options.coord_data_only {
        return var.is_coordinate_variable();
    }
    true
}

/// Determine whether a group (or any of its descendants) matches `-g`.
pub(crate) fn include_group(group_path: &str, group_name: &str, options: &DumpOptions) -> bool {
    let Some(list) = &options.groups else {
        return true;
    };
    list.iter().any(|sel| {
        let trimmed = sel.trim_matches('/');
        trimmed == group_path || trimmed == group_name
    })
}

/// Check if any group in a subtree matches `-g`.
pub(crate) fn subtree_matches_group_filter(
    group: &NcGroup,
    group_path: &str,
    options: &DumpOptions,
) -> bool {
    if include_group(group_path, &group.name, options) {
        return true;
    }
    group.groups.iter().any(|child| {
        let child_path = join_path(group_path, &child.name);
        subtree_matches_group_filter(child, &child_path, options)
    })
}

/// Determine whether a value matches a variable's `_FillValue` (or default fill when absent).
pub(crate) fn value_is_fill_i128(val: i128, var: &NcVariable, default_fill: i128) -> bool {
    match var.attribute("_FillValue").map(|a| &a.value) {
        Some(NcAttrValue::Bytes(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UBytes(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Shorts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UShorts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Ints(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInts(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::Int64s(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInt64s(v)) => v.first().is_some_and(|&f| i128::from(f) == val),
        None => val == default_fill && !matches!(var.dtype, NcType::Byte),
        _ => false,
    }
}

pub(crate) fn value_is_fill_f32(val: f32, var: &NcVariable) -> bool {
    let target = var
        .attribute("_FillValue")
        .and_then(|a| match &a.value {
            NcAttrValue::Floats(v) => v.first().copied(),
            _ => None,
        })
        .unwrap_or(NC_FILL_FLOAT);
    if target.is_nan() {
        false
    } else {
        val.to_bits() == target.to_bits()
    }
}

pub(crate) fn value_is_fill_f64(val: f64, var: &NcVariable) -> bool {
    let target = var
        .attribute("_FillValue")
        .and_then(|a| match &a.value {
            NcAttrValue::Doubles(v) => v.first().copied(),
            _ => None,
        })
        .unwrap_or(NC_FILL_DOUBLE);
    if target.is_nan() {
        false
    } else {
        val.to_bits() == target.to_bits()
    }
}

pub(crate) fn default_fill_i128(dtype: &NcType) -> Option<i128> {
    match dtype {
        NcType::Byte => Some(i128::from(NC_FILL_BYTE)),
        NcType::Char => Some(i128::from(NC_FILL_CHAR)),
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

/// Format optional CF time strings for `-t` / `-tc` mode.
#[cfg(feature = "cf")]
pub(crate) fn try_decode_cf_time_strings(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
) -> Result<Option<Vec<String>>> {
    use netcdf_reader::cf::{
        decode_char_times, decode_times_exact, is_char_time_variable, time_ref_from_variable,
    };
    if is_char_time_variable(var) {
        let bytes = file.read_char_bytes(var_path)?;
        let raw: Vec<u8> = bytes.iter().copied().collect();
        return match decode_char_times(var, &raw) {
            Ok(dts) => Ok(Some(
                dts.into_iter().map(|dt| format_iso_datetime(&dt)).collect(),
            )),
            Err(_) => Ok(None),
        };
    }
    let Some(time_ref) = (match time_ref_from_variable(var) {
        Ok(opt) => opt,
        Err(_) => return Ok(None),
    }) else {
        return Ok(None);
    };
    if !matches!(
        var.dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
            | NcType::Float
            | NcType::Double
    ) {
        return Ok(None);
    }
    let arr = file.read_variable_as_f64(var_path)?;
    let vals: Vec<f64> = arr.iter().copied().collect();
    match decode_times_exact(&vals, &time_ref) {
        Ok(dts) => Ok(Some(
            dts.into_iter().map(|dt| format_iso_datetime(&dt)).collect(),
        )),
        Err(_) => Ok(None),
    }
}

#[cfg(not(feature = "cf"))]
pub(crate) fn try_decode_cf_time_strings(
    _file: &NcFile,
    _var: &NcVariable,
    _var_path: &str,
) -> Result<Option<Vec<String>>> {
    Ok(None)
}

#[cfg(feature = "cf")]
fn format_iso_datetime(dt: &netcdf_reader::cf::CfDateTime) -> String {
    if dt.nanosecond != 0 {
        let frac = format!("{:09}", dt.nanosecond);
        let trimmed = frac.trim_end_matches('0');
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{trimmed}",
            dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second
        )
    } else if dt.hour == 0 && dt.minute == 0 && dt.second == 0 {
        format!("{:04}-{:02}-{:02}", dt.year, dt.month, dt.day)
    } else {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second
        )
    }
}

/// Callback-based streaming reader for a variable's flattened row-major elements.
///
/// Streams in outer-axis slabs when a variable has more than [`STREAM_BATCH_ELEMENTS`]
/// elements so dumping huge files never materializes the full dataset in memory.
pub(crate) fn for_each_variable_batch<F>(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    mut on_batch: F,
) -> Result<()>
where
    F: FnMut(VariableBatch<'_>) -> Result<()>,
{
    let shape = var.shape();
    let total = checked_shape_elements(&shape, "variable element count")?;
    if total == 0 {
        return Ok(());
    }
    if matches!(var.dtype, NcType::Char) {
        let raw = file.read_char_bytes(var_path)?;
        let bytes: Vec<u8> = raw.iter().copied().collect();
        return on_batch(VariableBatch::CharBytes(&bytes, &shape));
    }
    if matches!(var.dtype, NcType::String) {
        let strings = file.read_variable_as_strings(var_path)?;
        return on_batch(VariableBatch::Strings(&strings));
    }
    #[cfg(feature = "netcdf4")]
    if !var.dtype.is_primitive() {
        let values = file.read_variable_user_defined(var_path)?;
        let flat: Vec<NcValue> = values.into_iter().collect();
        return on_batch(VariableBatch::UserDefined(&flat));
    }
    #[cfg(not(feature = "netcdf4"))]
    if !var.dtype.is_primitive() {
        return Err(CdlError::InvalidOption(
            "NetCDF-4 support is required to dump user-defined variables".to_string(),
        ));
    }

    let step_outer = if shape.len() >= 2 && total > STREAM_BATCH_ELEMENTS {
        let inner = total / shape[0].max(1);
        let rows = (STREAM_BATCH_ELEMENTS / inner.max(1)).max(1);
        Some(rows)
    } else {
        None
    };

    macro_rules! stream_typed {
        ($ty:ty, $variant:ident) => {{
            if let Some(rows_per_batch) = step_outer {
                let outer = shape[0];
                let mut start = 0u64;
                while start < outer {
                    let end = start.saturating_add(rows_per_batch).min(outer);
                    let mut selections = Vec::with_capacity(shape.len());
                    selections.push(NcSliceInfoElem::Slice {
                        start,
                        end,
                        step: 1,
                    });
                    for &d in &shape[1..] {
                        selections.push(NcSliceInfoElem::Slice {
                            start: 0,
                            end: d,
                            step: 1,
                        });
                    }
                    let sel = NcSliceInfo { selections };
                    let arr = file.read_variable_slice::<$ty>(var_path, &sel)?;
                    let flat: Vec<$ty> = arr.into_iter().collect();
                    on_batch(VariableBatch::$variant(&flat))?;
                    start = end;
                }
            } else {
                let arr = file.read_variable::<$ty>(var_path)?;
                let flat: Vec<$ty> = arr.into_iter().collect();
                on_batch(VariableBatch::$variant(&flat))?;
            }
            Ok(())
        }};
    }

    match var.dtype {
        NcType::Byte => stream_typed!(i8, Bytes),
        NcType::UByte => stream_typed!(u8, UBytes),
        NcType::Short => stream_typed!(i16, Shorts),
        NcType::UShort => stream_typed!(u16, UShorts),
        NcType::Int => stream_typed!(i32, Ints),
        NcType::UInt => stream_typed!(u32, UInts),
        NcType::Int64 => stream_typed!(i64, Int64s),
        NcType::UInt64 => stream_typed!(u64, UInt64s),
        NcType::Float => stream_typed!(f32, Floats),
        NcType::Double => stream_typed!(f64, Doubles),
        _ => Err(CdlError::InvalidOption(format!(
            "unsupported variable dtype {:?}",
            var.dtype
        ))),
    }
}

/// Typed borrowed slice yielded while streaming a variable's data.
pub(crate) enum VariableBatch<'a> {
    Bytes(&'a [i8]),
    UBytes(&'a [u8]),
    Shorts(&'a [i16]),
    UShorts(&'a [u16]),
    Ints(&'a [i32]),
    UInts(&'a [u32]),
    Int64s(&'a [i64]),
    UInt64s(&'a [u64]),
    Floats(&'a [f32]),
    Doubles(&'a [f64]),
    CharBytes(&'a [u8], &'a [u64]),
    Strings(&'a [String]),
    #[cfg(feature = "netcdf4")]
    UserDefined(&'a [NcValue]),
}

/// Emit each element of a streamed variable batch as a formatted token.
pub(crate) fn emit_batch_tokens(
    batch: VariableBatch<'_>,
    precision: Option<(usize, usize)>,
    json_mode: bool,
    mut emit: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    let f32_p = precision.map(|(f, _)| f);
    let f64_p = precision.map(|(_, d)| d);
    macro_rules! emit_disp {
        ($slice:expr) => {
            for v in $slice {
                emit(&v.to_string())?;
            }
        };
    }
    match batch {
        VariableBatch::Bytes(s) => emit_disp!(s),
        VariableBatch::UBytes(s) => emit_disp!(s),
        VariableBatch::Shorts(s) => emit_disp!(s),
        VariableBatch::UShorts(s) => emit_disp!(s),
        VariableBatch::Ints(s) => emit_disp!(s),
        VariableBatch::UInts(s) => emit_disp!(s),
        VariableBatch::Int64s(s) => emit_disp!(s),
        VariableBatch::UInt64s(s) => emit_disp!(s),
        VariableBatch::Floats(s) => {
            for &v in s {
                let text = if json_mode {
                    format_f64_json(f64::from(v), f32_p)
                } else {
                    format_f64_plain(f64::from(v), f32_p)
                };
                emit(&text)?;
            }
        }
        VariableBatch::Doubles(s) => {
            for &v in s {
                let text = if json_mode {
                    format_f64_json(v, f64_p)
                } else {
                    format_f64_plain(v, f64_p)
                };
                emit(&text)?;
            }
        }
        VariableBatch::CharBytes(bytes, shape) => {
            for row in split_char_rows(bytes, shape) {
                let text = char_row_to_string(row);
                if json_mode {
                    emit(&format_json_string(&text))?;
                } else {
                    emit(&escape_xml(&text))?;
                }
            }
        }
        VariableBatch::Strings(strings) => {
            for s in strings {
                if json_mode {
                    emit(&format_json_string(s))?;
                } else {
                    emit(&escape_xml(s))?;
                }
            }
        }
        #[cfg(feature = "netcdf4")]
        VariableBatch::UserDefined(values) => {
            for val in values {
                if json_mode {
                    emit(&format_nc_value_json(val, precision))?;
                } else {
                    let raw = match val {
                        NcValue::Opaque(b) => format_opaque_hex(b),
                        other => format!("{other:?}"),
                    };
                    emit(&escape_xml(&raw))?;
                }
            }
        }
    }
    Ok(())
}

/// Split raw `NC_CHAR` bytes into string rows using the innermost dimension width.
pub(crate) fn split_char_rows<'a>(bytes: &'a [u8], shape: &[u64]) -> Vec<&'a [u8]> {
    let Some(&last) = shape.last() else {
        return vec![bytes];
    };
    let width = usize::try_from(last).unwrap_or(bytes.len());
    if width == 0 {
        return Vec::new();
    }
    bytes.chunks(width).collect()
}

/// Trim trailing NUL bytes from a fixed-width char row and convert losslessly to `String`.
pub(crate) fn char_row_to_string(row: &[u8]) -> String {
    let trimmed = match row.iter().position(|&b| b == 0) {
        Some(idx) => &row[..idx],
        None => row,
    };
    match std::str::from_utf8(trimmed) {
        Ok(s) => s.to_string(),
        Err(_) => trimmed.iter().map(|&b| b as char).collect(),
    }
}

/// Format an axis coordinate index comment for `-f c|fortran` or `-b c|fortran`.
pub(crate) fn format_index_comment(
    var_name: &str,
    flat_index: usize,
    dims: &[NcDimension],
    fortran: bool,
) -> String {
    if dims.is_empty() {
        return format!("{var_name}(0)");
    }
    let mut coords = vec![0usize; dims.len()];
    let mut rem = flat_index;
    for (idx, dim) in dims.iter().enumerate().rev() {
        let size = usize::try_from(dim.size).unwrap_or(1).max(1);
        coords[idx] = rem % size;
        rem /= size;
    }
    if fortran {
        let rev: Vec<String> = coords.iter().rev().map(|c| (c + 1).to_string()).collect();
        format!("{var_name}({})", rev.join(","))
    } else {
        let fwd: Vec<String> = coords.iter().map(|c| c.to_string()).collect();
        format!("{var_name}({})", fwd.join(","))
    }
}

fn join_mapped<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    let mut out = String::new();
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&f(item));
    }
    out
}

fn format_json_array<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&f(item));
    }
    out.push(']');
    out
}

fn format_json_scalar_or_array<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    if items.len() == 1 {
        f(&items[0])
    } else {
        format_json_array(items, f)
    }
}
