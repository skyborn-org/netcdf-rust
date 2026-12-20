//! Minimal RFC 8259 JSON writer shared by diff and CF-lint report formatters.

use std::fmt::Write as _;

/// Lightweight append-only builder for valid RFC 8259 JSON output.
#[derive(Debug, Default)]
pub(crate) struct JsonWriter {
    buf: String,
}

impl JsonWriter {
    pub(crate) fn new() -> Self {
        Self { buf: String::new() }
    }

    pub(crate) fn into_string(self) -> String {
        self.buf
    }

    pub(crate) fn raw(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    pub(crate) fn ch(&mut self, c: char) {
        self.buf.push(c);
    }

    pub(crate) fn comma(&mut self, first: &mut bool) {
        if *first {
            *first = false;
        } else {
            self.buf.push(',');
        }
    }

    pub(crate) fn string(&mut self, s: &str) {
        self.buf.push('"');
        for ch in s.chars() {
            match ch {
                '"' => self.buf.push_str("\\\""),
                '\\' => self.buf.push_str("\\\\"),
                '\x08' => self.buf.push_str("\\b"),
                '\x0c' => self.buf.push_str("\\f"),
                '\n' => self.buf.push_str("\\n"),
                '\r' => self.buf.push_str("\\r"),
                '\t' => self.buf.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(self.buf, "\\u{:04x}", c as u32);
                }
                c => self.buf.push(c),
            }
        }
        self.buf.push('"');
    }

    pub(crate) fn opt_string(&mut self, val: Option<&str>) {
        match val {
            Some(s) => self.string(s),
            None => self.buf.push_str("null"),
        }
    }

    pub(crate) fn bool(&mut self, val: bool) {
        self.buf.push_str(if val { "true" } else { "false" });
    }

    pub(crate) fn u64(&mut self, val: u64) {
        let _ = write!(self.buf, "{val}");
    }

    pub(crate) fn usize(&mut self, val: usize) {
        let _ = write!(self.buf, "{val}");
    }

    pub(crate) fn opt_u64(&mut self, val: Option<u64>) {
        match val {
            Some(v) => self.u64(v),
            None => self.buf.push_str("null"),
        }
    }

    /// Encode an `f64` as strict RFC 8259 JSON (strings for `NaN`/`±Infinity`, `null` for `None`).
    pub(crate) fn opt_f64(&mut self, val: Option<f64>) {
        match val {
            Some(v) if v.is_finite() => {
                let normalized = if v == 0.0 { 0.0 } else { v };
                let _ = write!(self.buf, "{normalized}");
            }
            Some(v) if v.is_infinite() => {
                self.string(if v.is_sign_positive() {
                    "Infinity"
                } else {
                    "-Infinity"
                });
            }
            Some(_) => self.string("NaN"),
            None => self.buf.push_str("null"),
        }
    }

    pub(crate) fn u64_slice(&mut self, values: &[u64]) {
        self.buf.push('[');
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            self.u64(v);
        }
        self.buf.push(']');
    }

    pub(crate) fn key(&mut self, first: &mut bool, name: &str) {
        self.comma(first);
        self.string(name);
        self.buf.push(':');
    }

    pub(crate) fn kv_str(&mut self, first: &mut bool, name: &str, val: &str) {
        self.key(first, name);
        self.string(val);
    }

    pub(crate) fn kv_opt_str(&mut self, first: &mut bool, name: &str, val: Option<&str>) {
        self.key(first, name);
        self.opt_string(val);
    }

    pub(crate) fn kv_bool(&mut self, first: &mut bool, name: &str, val: bool) {
        self.key(first, name);
        self.bool(val);
    }

    pub(crate) fn kv_u64(&mut self, first: &mut bool, name: &str, val: u64) {
        self.key(first, name);
        self.u64(val);
    }

    pub(crate) fn kv_usize(&mut self, first: &mut bool, name: &str, val: usize) {
        self.key(first, name);
        self.usize(val);
    }

    pub(crate) fn kv_opt_u64(&mut self, first: &mut bool, name: &str, val: Option<u64>) {
        self.key(first, name);
        self.opt_u64(val);
    }

    pub(crate) fn kv_opt_f64(&mut self, first: &mut bool, name: &str, val: Option<f64>) {
        self.key(first, name);
        self.opt_f64(val);
    }
}
