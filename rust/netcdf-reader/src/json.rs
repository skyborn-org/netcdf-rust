//! Minimal RFC 8259 JSON writer delegating to [`netcdf_core::json::JsonWriter`].

/// Lightweight append-only builder for valid RFC 8259 JSON output.
#[derive(Debug, Default)]
pub(crate) struct JsonWriter(netcdf_core::json::JsonWriter);

impl JsonWriter {
    pub(crate) fn new() -> Self {
        Self(netcdf_core::json::JsonWriter::new())
    }

    pub(crate) fn into_string(self) -> String {
        self.0.into_string()
    }

    pub(crate) fn raw(&mut self, s: &str) {
        self.0.raw(s);
    }

    pub(crate) fn ch(&mut self, c: char) {
        self.0.ch(c);
    }

    pub(crate) fn u64_slice(&mut self, values: &[u64]) {
        self.0.u64_slice(values);
    }

    pub(crate) fn key(&mut self, first: &mut bool, name: &str) {
        self.0.key(first, name);
    }

    pub(crate) fn kv_str(&mut self, first: &mut bool, name: &str, val: &str) {
        self.0.kv_str(first, name, val);
    }

    pub(crate) fn kv_opt_str(&mut self, first: &mut bool, name: &str, val: Option<&str>) {
        self.0.kv_opt_str(first, name, val);
    }

    pub(crate) fn kv_bool(&mut self, first: &mut bool, name: &str, val: bool) {
        self.0.kv_bool(first, name, val);
    }

    pub(crate) fn kv_u64(&mut self, first: &mut bool, name: &str, val: u64) {
        self.0.kv_u64(first, name, val);
    }

    pub(crate) fn kv_usize(&mut self, first: &mut bool, name: &str, val: usize) {
        self.0.kv_usize(first, name, val);
    }

    pub(crate) fn kv_opt_u64(&mut self, first: &mut bool, name: &str, val: Option<u64>) {
        self.0.kv_opt_u64(first, name, val);
    }

    #[cfg(feature = "cf")]
    pub(crate) fn opt_f64(&mut self, val: Option<f64>) {
        self.0.opt_f64_or_string(val);
    }

    pub(crate) fn kv_opt_f64(&mut self, first: &mut bool, name: &str, val: Option<f64>) {
        self.0.kv_opt_f64_or_string(first, name, val);
    }
}
