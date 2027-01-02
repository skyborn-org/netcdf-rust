//! Shared literal formatting, escaping, type naming, and streaming value reading
//! reused across CDL, NcML, and JSON emitters.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use netcdf_core::{
    checked_shape_elements, NcAttrValue, NcDimension, NcEnumMember, NcEnumValue, NcGroup,
    NcIntegerValue, NcSliceInfo, NcSliceInfoElem, NcType, NcValue, NcVariable, NC_FILL_BYTE,
    NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT,
    NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_reader::{NcByteOrder, NcFile, NcStorageLayout, NcVariableStorageInfo};

use crate::{CdlError, DumpOptions, Result};

/// Maximum elements fetched or prefilled per slice batch.
pub(crate) const STREAM_BATCH_ELEMENTS: u64 = 4096;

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

fn is_plain_cdl_ident_char(idx: usize, ch: char) -> bool {
    if idx == 0 {
        ch.is_ascii_alphabetic() || ch == '_'
    } else {
        ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' || ch == '+'
    }
}

/// Format a CDL identifier, escaping leading digits, reserved keywords, and special chars.
pub fn format_cdl_ident(name: &str) -> String {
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

fn cdl_string_escape(b: u8) -> Option<&'static str> {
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

/// Escape a string as a double-quoted CDL literal.
pub fn format_cdl_string(s: &str) -> String {
    format_cdl_string_inner(s, false)
}

fn format_cdl_string_inner(s: &str, escape_c1: bool) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        let code = ch as u32;
        if code < 0x80 {
            if let Some(esc) = cdl_string_escape(ch as u8) {
                out.push_str(esc);
                continue;
            }
        }
        if code < 0x20 || code == 0x7f || (escape_c1 && (0x80..=0x9f).contains(&code)) {
            let _ = write!(out, "\\{:03o}", code);
        } else {
            out.push(ch);
        }
    }
    out.push('"');
    out
}

/// Format raw `NC_CHAR` row bytes as a double-quoted CDL literal, stopping at the
/// first NUL byte and octal-escaping non-UTF-8 sequences matching `ncdump`.
pub(crate) fn format_cdl_char_bytes(row: &[u8]) -> String {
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
        if let Some(esc) = cdl_string_escape(b) {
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

/// Format an `NC_CHAR` attribute string as a double-quoted CDL literal,
/// octal-escaping C1 control code points (`U+0080..=U+009F`).
pub(crate) fn format_cdl_char_attr(s: &str) -> String {
    format_cdl_string_inner(s, true)
}

/// Escape XML text or attribute values safely.
#[cfg(any(feature = "ncml", feature = "json"))]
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
#[cfg(any(feature = "ncml", feature = "json"))]
pub(crate) fn format_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        let code = ch as u32;
        if code < 0x80 {
            if let Some(esc) = cdl_string_escape(ch as u8) {
                out.push_str(esc);
                continue;
            }
        }
        if code < 0x20 {
            let _ = write!(out, "\\u{:04x}", code);
        } else {
            out.push(ch);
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
pub fn format_f64_cdl(v: f64, precision: Option<usize>, include_suffix: bool) -> String {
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
#[cfg(any(feature = "ncml", feature = "json"))]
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
#[cfg(any(feature = "ncml", feature = "json"))]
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
#[cfg(any(feature = "json", all(feature = "ncml", feature = "netcdf4")))]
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
        NcAttrValue::Chars(s) => format_cdl_char_attr(s),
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

/// Return the explicit CDL attribute type prefix when untyped literals would be ambiguous or invalid.
pub(crate) fn format_cdl_attr_type_prefix(value: &NcAttrValue, registry: &TypeRegistry) -> String {
    match value {
        NcAttrValue::Strings(_) => "string ".to_string(),
        NcAttrValue::UserDefined { dtype, .. } => {
            format!("{} ", format_cdl_ident(&registry.type_name(dtype)))
        }
        _ => String::new(),
    }
}

/// Reconstruct an enum [`NcAttrValue::UserDefined`] from its integer representation and `raw_type`.
pub(crate) fn enum_attr_from_meta(
    value: &NcAttrValue,
    raw_type: Option<&NcType>,
) -> Option<NcAttrValue> {
    let Some(dtype @ NcType::Enum { members, .. }) = raw_type else {
        return None;
    };
    let int_values: Vec<NcIntegerValue> = match value {
        NcAttrValue::Bytes(v) => v.iter().copied().map(NcIntegerValue::I8).collect(),
        NcAttrValue::UBytes(v) => v.iter().copied().map(NcIntegerValue::U8).collect(),
        NcAttrValue::Shorts(v) => v.iter().copied().map(NcIntegerValue::I16).collect(),
        NcAttrValue::UShorts(v) => v.iter().copied().map(NcIntegerValue::U16).collect(),
        NcAttrValue::Ints(v) => v.iter().copied().map(NcIntegerValue::I32).collect(),
        NcAttrValue::UInts(v) => v.iter().copied().map(NcIntegerValue::U32).collect(),
        NcAttrValue::Int64s(v) => v.iter().copied().map(NcIntegerValue::I64).collect(),
        NcAttrValue::UInt64s(v) => v.iter().copied().map(NcIntegerValue::U64).collect(),
        _ => return None,
    };
    let values = int_values
        .into_iter()
        .map(|iv| {
            let member = enum_member_name(members, iv).map(str::to_string);
            NcValue::Enum(NcEnumValue { value: iv, member })
        })
        .collect();
    Some(NcAttrValue::UserDefined {
        dtype: dtype.clone(),
        values,
    })
}

/// Format an [`NcAttrValue`] as a JSON value literal.
#[cfg(feature = "json")]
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

#[cfg(feature = "json")]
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

/// Candidate single-character NcML separators (excludes `&` and `;` to stay clear of XML entities).
#[cfg(feature = "ncml")]
const NCML_SEP_CANDIDATES: &[char] =
    &['|', ',', '\t', '~', '^', '\u{241f}', '\u{241e}', '\u{00a7}'];
#[cfg(feature = "ncml")]
const NCML_PUA_START: u32 = 0xE000;
#[cfg(feature = "ncml")]
const NCML_PUA_END: u32 = 0xF8FF;

/// Bounded-memory tracker selecting a single-character NcML separator absent from all strings.
#[cfg(feature = "ncml")]
pub(crate) struct NcmlSeparatorChooser {
    seen_candidates: [bool; NCML_SEP_CANDIDATES.len()],
    seen_pua: Vec<bool>,
}

#[cfg(feature = "ncml")]
impl NcmlSeparatorChooser {
    pub(crate) fn new() -> Self {
        Self {
            seen_candidates: [false; NCML_SEP_CANDIDATES.len()],
            seen_pua: Vec::new(),
        }
    }

    pub(crate) fn observe(&mut self, text: &str) {
        for ch in text.chars() {
            if let Some(idx) = NCML_SEP_CANDIDATES.iter().position(|&c| c == ch) {
                self.seen_candidates[idx] = true;
            } else if (NCML_PUA_START..=NCML_PUA_END).contains(&(ch as u32)) {
                if self.seen_pua.is_empty() {
                    self.seen_pua
                        .resize((NCML_PUA_END - NCML_PUA_START + 1) as usize, false);
                }
                self.seen_pua[(ch as u32 - NCML_PUA_START) as usize] = true;
            }
        }
    }

    pub(crate) fn finish(&self) -> Result<String> {
        if let Some(idx) = self.seen_candidates.iter().position(|&used| !used) {
            return Ok(NCML_SEP_CANDIDATES[idx].to_string());
        }
        if self.seen_pua.is_empty() {
            return Ok(char::from_u32(NCML_PUA_START).unwrap_or('|').to_string());
        }
        if let Some(offset) = self.seen_pua.iter().position(|&used| !used) {
            let code = NCML_PUA_START + offset as u32;
            if let Some(ch) = char::from_u32(code) {
                return Ok(ch.to_string());
            }
        }
        Err(CdlError::InvalidOption(
            "cannot select a collision-free NcML string separator".to_string(),
        ))
    }
}

/// Choose a collision-free NcML separator for an in-memory sequence of strings.
#[cfg(feature = "ncml")]
pub(crate) fn choose_ncml_separator<'a>(
    items: impl IntoIterator<Item = &'a str>,
) -> Result<String> {
    let mut chooser = NcmlSeparatorChooser::new();
    for item in items {
        chooser.observe(item);
    }
    chooser.finish()
}

/// Format optional CF time strings for `-t` / `-tc` mode (`None` marks fill/missing entries).
#[cfg(feature = "cf")]
pub(crate) fn try_decode_cf_time_strings(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
) -> Result<Option<Vec<Option<String>>>> {
    use netcdf_reader::cf::{
        decode_char_times, decode_time_exact, is_char_time_variable, time_ref_from_variable,
    };
    if is_char_time_variable(var) {
        let bytes = file.read_char_bytes(var_path)?;
        let raw: Vec<u8> = bytes.iter().copied().collect();
        return match decode_char_times(var, &raw) {
            Ok(dts) => Ok(Some(
                dts.into_iter()
                    .map(|dt| Some(format_iso_datetime(&dt)))
                    .collect(),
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

    macro_rules! decode_int_times {
        ($ty:ty, $default_fill:expr) => {{
            let arr = file.read_variable::<$ty>(var_path)?;
            let mut out = Vec::with_capacity(arr.len());
            for &val in &arr {
                let v128 = i128::from(val);
                if value_is_fill_i128(v128, var, i128::from($default_fill))
                    || attr_contains_i128(var, "missing_value", v128)
                {
                    out.push(None);
                } else {
                    match decode_time_exact(val as f64, &time_ref) {
                        Ok(dt) => out.push(Some(format_iso_datetime(&dt))),
                        Err(_) => return Ok(None),
                    }
                }
            }
            out
        }};
    }

    let decoded = match var.dtype {
        NcType::Byte => decode_int_times!(i8, NC_FILL_BYTE),
        NcType::UByte => decode_int_times!(u8, NC_FILL_UBYTE),
        NcType::Short => decode_int_times!(i16, NC_FILL_SHORT),
        NcType::UShort => decode_int_times!(u16, NC_FILL_USHORT),
        NcType::Int => decode_int_times!(i32, NC_FILL_INT),
        NcType::UInt => decode_int_times!(u32, NC_FILL_UINT),
        NcType::Int64 => decode_int_times!(i64, NC_FILL_INT64),
        NcType::UInt64 => decode_int_times!(u64, NC_FILL_UINT64),
        NcType::Float => {
            let arr = file.read_variable::<f32>(var_path)?;
            let mut out = Vec::with_capacity(arr.len());
            for &val in &arr {
                if val.is_nan()
                    || value_is_fill_f32(val, var)
                    || attr_contains_f32(var, "missing_value", val)
                {
                    out.push(None);
                } else {
                    match decode_time_exact(f64::from(val), &time_ref) {
                        Ok(dt) => out.push(Some(format_iso_datetime(&dt))),
                        Err(_) => return Ok(None),
                    }
                }
            }
            out
        }
        NcType::Double => {
            let arr = file.read_variable::<f64>(var_path)?;
            let mut out = Vec::with_capacity(arr.len());
            for &val in &arr {
                if val.is_nan()
                    || value_is_fill_f64(val, var)
                    || attr_contains_f64(var, "missing_value", val)
                {
                    out.push(None);
                } else {
                    match decode_time_exact(val, &time_ref) {
                        Ok(dt) => out.push(Some(format_iso_datetime(&dt))),
                        Err(_) => return Ok(None),
                    }
                }
            }
            out
        }
        _ => return Ok(None),
    };
    Ok(Some(decoded))
}

#[cfg(feature = "cf")]
fn attr_contains_i128(var: &NcVariable, name: &str, val: i128) -> bool {
    match var.attribute(name).map(|a| &a.value) {
        Some(NcAttrValue::Bytes(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::UBytes(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::Shorts(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::UShorts(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::Ints(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInts(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::Int64s(v)) => v.iter().any(|&f| i128::from(f) == val),
        Some(NcAttrValue::UInt64s(v)) => v.iter().any(|&f| i128::from(f) == val),
        _ => false,
    }
}

#[cfg(feature = "cf")]
fn attr_contains_f32(var: &NcVariable, name: &str, val: f32) -> bool {
    match var.attribute(name).map(|a| &a.value) {
        Some(NcAttrValue::Floats(v)) => v
            .iter()
            .any(|&f| (f.is_nan() && val.is_nan()) || f.to_bits() == val.to_bits()),
        Some(NcAttrValue::Doubles(v)) => v.iter().any(|&f| {
            let f32v = f as f32;
            (f32v.is_nan() && val.is_nan()) || f32v.to_bits() == val.to_bits()
        }),
        _ => false,
    }
}

#[cfg(feature = "cf")]
fn attr_contains_f64(var: &NcVariable, name: &str, val: f64) -> bool {
    match var.attribute(name).map(|a| &a.value) {
        Some(NcAttrValue::Doubles(v)) => v
            .iter()
            .any(|&f| (f.is_nan() && val.is_nan()) || f.to_bits() == val.to_bits()),
        Some(NcAttrValue::Floats(v)) => v.iter().any(|&f| {
            let f64v = f64::from(f);
            (f64v.is_nan() && val.is_nan()) || f64v.to_bits() == val.to_bits()
        }),
        _ => false,
    }
}

#[cfg(not(feature = "cf"))]
pub(crate) fn try_decode_cf_time_strings(
    _file: &NcFile,
    _var: &NcVariable,
    _var_path: &str,
) -> Result<Option<Vec<Option<String>>>> {
    Ok(None)
}

#[cfg(feature = "cf")]
fn format_iso_year(year: i32) -> String {
    if year < 0 {
        format!("-{:04}", year.unsigned_abs())
    } else {
        format!("{year:04}")
    }
}

#[cfg(feature = "cf")]
fn format_iso_datetime(dt: &netcdf_reader::cf::CfDateTime) -> String {
    let date = format!("{}-{:02}-{:02}", format_iso_year(dt.year), dt.month, dt.day);
    if dt.nanosecond != 0 {
        let frac = format!("{:09}", dt.nanosecond);
        let trimmed = frac.trim_end_matches('0');
        format!(
            "{date} {:02}:{:02}:{:02}.{trimmed}",
            dt.hour, dt.minute, dt.second
        )
    } else if dt.hour == 0 && dt.minute == 0 && dt.second == 0 {
        date
    } else {
        format!("{date} {:02}:{:02}:{:02}", dt.hour, dt.minute, dt.second)
    }
}

/// Partition `shape` into row-major contiguous hyperslabs of at most `max_elems` elements.
///
/// When `allow_innermost_split` is `false` (used for `NC_CHAR` rows), the innermost axis is
/// kept whole so individual string rows are never split across batches.
pub(crate) fn for_each_slab(
    shape: &[u64],
    max_elems: u64,
    allow_innermost_split: bool,
    on_slab: &mut dyn FnMut(NcSliceInfo, Vec<u64>) -> Result<()>,
) -> Result<()> {
    let total = checked_shape_elements(shape, "variable element count")?;
    if total == 0 {
        return Ok(());
    }
    if shape.is_empty() || total <= max_elems {
        let selections = shape
            .iter()
            .map(|&d| NcSliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect();
        return on_slab(NcSliceInfo { selections }, shape.to_vec());
    }
    let last_splittable = if allow_innermost_split {
        shape.len() - 1
    } else {
        if shape.len() < 2 {
            let selections = shape
                .iter()
                .map(|&d| NcSliceInfoElem::Slice {
                    start: 0,
                    end: d,
                    step: 1,
                })
                .collect();
            return on_slab(NcSliceInfo { selections }, shape.to_vec());
        }
        shape.len() - 2
    };

    let mut split_ax = last_splittable;
    let mut inner_elems = 1u64;
    for &extent in shape.iter().skip(split_ax + 1) {
        inner_elems = inner_elems.saturating_mul(extent.max(1));
    }
    while split_ax > 0 {
        let candidate = inner_elems.saturating_mul(shape[split_ax].max(1));
        if candidate <= max_elems {
            inner_elems = candidate;
            split_ax -= 1;
        } else {
            break;
        }
    }
    let step = (max_elems / inner_elems.max(1)).max(1);
    let mut prefix = vec![0u64; split_ax];
    loop {
        let split_len = shape[split_ax];
        let mut start = 0u64;
        while start < split_len {
            let end = start.saturating_add(step).min(split_len);
            let mut selections = Vec::with_capacity(shape.len());
            let mut slab_shape = Vec::with_capacity(shape.len());
            for &idx in &prefix {
                selections.push(NcSliceInfoElem::Slice {
                    start: idx,
                    end: idx + 1,
                    step: 1,
                });
                slab_shape.push(1);
            }
            selections.push(NcSliceInfoElem::Slice {
                start,
                end,
                step: 1,
            });
            slab_shape.push(end - start);
            for &d in &shape[(split_ax + 1)..] {
                selections.push(NcSliceInfoElem::Slice {
                    start: 0,
                    end: d,
                    step: 1,
                });
                slab_shape.push(d);
            }
            on_slab(NcSliceInfo { selections }, slab_shape)?;
            start = end;
        }
        let mut carry = split_ax;
        loop {
            if carry == 0 {
                return Ok(());
            }
            carry -= 1;
            prefix[carry] += 1;
            if prefix[carry] < shape[carry] {
                break;
            }
            prefix[carry] = 0;
        }
    }
}

/// Callback-based streaming reader for a variable's flattened row-major elements.
///
/// Streams in bounded slabs of at most [`STREAM_BATCH_ELEMENTS`] elements for numeric,
/// `String`, user-defined, and rank >= 2 `Char` variables (rank-1 `Char` represents a
/// single string token and is yielded whole).
pub(crate) fn for_each_variable_batch(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    on_batch: &mut dyn FnMut(VariableBatch<'_>) -> Result<()>,
) -> Result<()> {
    let shape = var.shape();
    let total = checked_shape_elements(&shape, "variable element count")?;
    if total == 0 {
        return Ok(());
    }
    if matches!(var.dtype, NcType::Char) {
        if shape.len() >= 2 && total > STREAM_BATCH_ELEMENTS {
            return for_each_slab(
                &shape,
                STREAM_BATCH_ELEMENTS,
                false,
                &mut |sel, slab_shape| {
                    let raw = file.read_char_slice(var_path, &sel)?;
                    let bytes: Vec<u8> = raw.into_iter().collect();
                    on_batch(VariableBatch::CharBytes(&bytes, &slab_shape))
                },
            );
        }
        let raw = file.read_char_bytes(var_path)?;
        let bytes: Vec<u8> = raw.into_iter().collect();
        return on_batch(VariableBatch::CharBytes(&bytes, &shape));
    }
    if matches!(var.dtype, NcType::String) {
        if !shape.is_empty() && total > STREAM_BATCH_ELEMENTS {
            return for_each_slab(&shape, STREAM_BATCH_ELEMENTS, true, &mut |sel, _| {
                let strings = file.read_variable_strings_slice(var_path, &sel)?;
                on_batch(VariableBatch::Strings(&strings))
            });
        }
        let strings = file.read_variable_as_strings(var_path)?;
        return on_batch(VariableBatch::Strings(&strings));
    }
    #[cfg(feature = "netcdf4")]
    if !var.dtype.is_primitive() {
        if !shape.is_empty() && total > STREAM_BATCH_ELEMENTS {
            return for_each_slab(&shape, STREAM_BATCH_ELEMENTS, true, &mut |sel, _| {
                let values = file.read_variable_user_defined_slice(var_path, &sel)?;
                let flat: Vec<NcValue> = values.into_iter().collect();
                on_batch(VariableBatch::UserDefined(&flat))
            });
        }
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

    macro_rules! stream_typed {
        ($ty:ty, $variant:ident) => {{
            if !shape.is_empty() && total > STREAM_BATCH_ELEMENTS {
                for_each_slab(&shape, STREAM_BATCH_ELEMENTS, true, &mut |sel, _| {
                    let arr = file.read_variable_slice::<$ty>(var_path, &sel)?;
                    let flat: Vec<$ty> = arr.into_iter().collect();
                    on_batch(VariableBatch::$variant(&flat))
                })
            } else {
                let arr = file.read_variable::<$ty>(var_path)?;
                let flat: Vec<$ty> = arr.into_iter().collect();
                on_batch(VariableBatch::$variant(&flat))
            }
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
#[cfg(any(feature = "ncml", feature = "json"))]
pub(crate) fn emit_batch_tokens(
    batch: VariableBatch<'_>,
    precision: Option<(usize, usize)>,
    json_mode: bool,
    emit: &mut dyn FnMut(&str) -> Result<()>,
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
#[cfg(any(feature = "ncml", feature = "json"))]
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

#[cfg(feature = "json")]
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

#[cfg(feature = "json")]
fn format_json_scalar_or_array<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    if items.len() == 1 {
        f(&items[0])
    } else {
        format_json_array(items, f)
    }
}

#[cfg(test)]
mod tests {
    use super::format_cdl_ident;

    #[test]
    fn format_cdl_ident_escapes_control_digits_keywords_and_specials() {
        assert_eq!(format_cdl_ident("123var"), "\\123var");
        assert_eq!(format_cdl_ident("data"), "\\data");
        assert_eq!(format_cdl_ident("netcdf"), "\\netcdf");
        assert_eq!(format_cdl_ident("group"), "\\group");
        assert_eq!(format_cdl_ident("UNLIMITED"), "\\UNLIMITED");
        assert_eq!(format_cdl_ident("unlimited"), "\\unlimited");
        assert_eq!(format_cdl_ident("a&b"), "a\\&b");
        assert_eq!(format_cdl_ident("a*b"), "a\\*b");
        assert_eq!(format_cdl_ident("a\tb"), "a\\\tb");
        assert_eq!(format_cdl_ident("a[0]"), "a\\[0\\]");
        assert_eq!(format_cdl_ident("plain_name-1.0+"), "plain_name-1.0+");
    }
}
