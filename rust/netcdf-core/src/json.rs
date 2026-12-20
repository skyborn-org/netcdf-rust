//! Minimal RFC 8259 JSON builder shared across reporting crates.

use std::fmt::Write as _;

/// Lightweight append-only builder for valid RFC 8259 JSON output.
#[derive(Debug, Default)]
pub struct JsonWriter {
    buf: String,
}

impl JsonWriter {
    /// Create an empty JSON buffer.
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Create a JSON buffer with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: String::with_capacity(capacity),
        }
    }

    /// Consume the builder and return the formatted JSON string.
    pub fn into_string(self) -> String {
        self.buf
    }

    /// Append raw, already-valid JSON syntax.
    pub fn raw(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    /// Append a single raw character (such as `{`, `}`, `[`, `]`).
    pub fn ch(&mut self, c: char) {
        self.buf.push(c);
    }

    /// Append a comma before every element except the first.
    pub fn comma(&mut self, first: &mut bool) {
        if *first {
            *first = false;
        } else {
            self.buf.push(',');
        }
    }

    /// Append a JSON-escaped quoted string.
    pub fn string(&mut self, s: &str) {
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

    /// Append a quoted string or `null`.
    pub fn opt_string(&mut self, val: Option<&str>) {
        match val {
            Some(s) => self.string(s),
            None => self.buf.push_str("null"),
        }
    }

    /// Append a JSON boolean.
    pub fn bool(&mut self, val: bool) {
        self.buf.push_str(if val { "true" } else { "false" });
    }

    /// Append a `u64` integer.
    pub fn u64(&mut self, val: u64) {
        let _ = write!(self.buf, "{val}");
    }

    /// Append a `u128` integer.
    pub fn u128(&mut self, val: u128) {
        let _ = write!(self.buf, "{val}");
    }

    /// Append a `usize` integer.
    pub fn usize(&mut self, val: usize) {
        let _ = write!(self.buf, "{val}");
    }

    /// Append an `i32` integer.
    pub fn i32(&mut self, val: i32) {
        let _ = write!(self.buf, "{val}");
    }

    /// Append an optional `u32` integer or `null`.
    pub fn opt_u32(&mut self, val: Option<u32>) {
        match val {
            Some(v) => {
                let _ = write!(self.buf, "{v}");
            }
            None => self.buf.push_str("null"),
        }
    }

    /// Append an optional `u64` integer or `null`.
    pub fn opt_u64(&mut self, val: Option<u64>) {
        match val {
            Some(v) => self.u64(v),
            None => self.buf.push_str("null"),
        }
    }

    /// Encode a finite `f64` as a JSON number and non-finite values as `null`.
    pub fn f64_or_null(&mut self, val: f64) {
        if val.is_finite() {
            let normalized = if val == 0.0 { 0.0 } else { val };
            let _ = write!(self.buf, "{normalized}");
        } else {
            self.buf.push_str("null");
        }
    }

    /// Encode an optional `f64` using quoted strings for `NaN`/`Infinity`/`-Infinity`.
    pub fn opt_f64_or_string(&mut self, val: Option<f64>) {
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

    /// Append a JSON array of `u64` values.
    pub fn u64_slice(&mut self, values: &[u64]) {
        self.buf.push('[');
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            self.u64(v);
        }
        self.buf.push(']');
    }

    /// Append `"name":` with automatic comma handling.
    pub fn key(&mut self, first: &mut bool, name: &str) {
        self.comma(first);
        self.string(name);
        self.buf.push(':');
    }

    pub fn kv_str(&mut self, first: &mut bool, name: &str, val: &str) {
        self.key(first, name);
        self.string(val);
    }

    pub fn kv_opt_str(&mut self, first: &mut bool, name: &str, val: Option<&str>) {
        self.key(first, name);
        self.opt_string(val);
    }

    pub fn kv_bool(&mut self, first: &mut bool, name: &str, val: bool) {
        self.key(first, name);
        self.bool(val);
    }

    pub fn kv_u64(&mut self, first: &mut bool, name: &str, val: u64) {
        self.key(first, name);
        self.u64(val);
    }

    pub fn kv_u128(&mut self, first: &mut bool, name: &str, val: u128) {
        self.key(first, name);
        self.u128(val);
    }

    pub fn kv_usize(&mut self, first: &mut bool, name: &str, val: usize) {
        self.key(first, name);
        self.usize(val);
    }

    pub fn kv_i32(&mut self, first: &mut bool, name: &str, val: i32) {
        self.key(first, name);
        self.i32(val);
    }

    pub fn kv_opt_u32(&mut self, first: &mut bool, name: &str, val: Option<u32>) {
        self.key(first, name);
        self.opt_u32(val);
    }

    pub fn kv_opt_u64(&mut self, first: &mut bool, name: &str, val: Option<u64>) {
        self.key(first, name);
        self.opt_u64(val);
    }

    pub fn kv_f64_or_null(&mut self, first: &mut bool, name: &str, val: f64) {
        self.key(first, name);
        self.f64_or_null(val);
    }

    pub fn kv_opt_f64_or_string(&mut self, first: &mut bool, name: &str, val: Option<f64>) {
        self.key(first, name);
        self.opt_f64_or_string(val);
    }

    pub fn kv_opt_u64_slice(&mut self, first: &mut bool, name: &str, vals: Option<&[u64]>) {
        self.key(first, name);
        match vals {
            Some(slice) => self.u64_slice(slice),
            None => self.buf.push_str("null"),
        }
    }
}
