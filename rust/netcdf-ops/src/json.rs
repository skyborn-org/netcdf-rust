//! Compact RFC 8259 JSON formatting helpers for report emitters.

use std::fmt::Write as _;

/// Append a JSON-escaped string (with surrounding double quotes) to `out`.
pub(crate) fn push_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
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
}

/// Append a comma before every field except the first.
pub(crate) fn sep(out: &mut String, first: &mut bool) {
    if *first {
        *first = false;
    } else {
        out.push(',');
    }
}

/// Emit `"key":` with comma handling.
pub(crate) fn key(out: &mut String, first: &mut bool, name: &str) {
    sep(out, first);
    push_str(out, name);
    out.push(':');
}

pub(crate) fn field_str(out: &mut String, first: &mut bool, name: &str, val: &str) {
    key(out, first, name);
    push_str(out, val);
}

pub(crate) fn field_opt_str(out: &mut String, first: &mut bool, name: &str, val: Option<&str>) {
    key(out, first, name);
    match val {
        Some(s) => push_str(out, s),
        None => out.push_str("null"),
    }
}

pub(crate) fn field_bool(out: &mut String, first: &mut bool, name: &str, val: bool) {
    key(out, first, name);
    out.push_str(if val { "true" } else { "false" });
}

pub(crate) fn field_u64(out: &mut String, first: &mut bool, name: &str, val: u64) {
    key(out, first, name);
    let _ = write!(out, "{val}");
}

pub(crate) fn field_u128(out: &mut String, first: &mut bool, name: &str, val: u128) {
    key(out, first, name);
    let _ = write!(out, "{val}");
}

pub(crate) fn field_usize(out: &mut String, first: &mut bool, name: &str, val: usize) {
    key(out, first, name);
    let _ = write!(out, "{val}");
}

pub(crate) fn field_i32(out: &mut String, first: &mut bool, name: &str, val: i32) {
    key(out, first, name);
    let _ = write!(out, "{val}");
}

pub(crate) fn field_opt_u64(out: &mut String, first: &mut bool, name: &str, val: Option<u64>) {
    key(out, first, name);
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

pub(crate) fn field_opt_u32(out: &mut String, first: &mut bool, name: &str, val: Option<u32>) {
    key(out, first, name);
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

pub(crate) fn field_f64(out: &mut String, first: &mut bool, name: &str, val: f64) {
    key(out, first, name);
    if val.is_finite() {
        let normalized = if val == 0.0 { 0.0 } else { val };
        let _ = write!(out, "{normalized}");
    } else {
        out.push_str("null");
    }
}

pub(crate) fn push_u64_array(out: &mut String, vals: &[u64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

pub(crate) fn field_opt_u64_array(
    out: &mut String,
    first: &mut bool,
    name: &str,
    vals: Option<&[u64]>,
) {
    key(out, first, name);
    match vals {
        Some(slice) => push_u64_array(out, slice),
        None => out.push_str("null"),
    }
}
