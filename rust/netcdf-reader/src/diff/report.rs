//! Text and strict RFC 8259 JSON formatters for [`DiffReport`].

use std::fmt::Write as _;

use crate::diff::{DiffReport, DiffSample, SchemaDiffRecord, VariableDiffStats};
use crate::json::JsonWriter;

impl DiffReport {
    /// Render a human-readable comparison summary and per-variable statistics table.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let status = if self.identical {
            "IDENTICAL"
        } else {
            "DIFFER"
        };
        let _ = writeln!(
            out,
            "Comparison: {status}{}",
            if self.truncated { " (truncated)" } else { "" }
        );
        let _ = writeln!(out, "  left:  {} ({})", self.left_path, self.left_format);
        let _ = writeln!(out, "  right: {} ({})", self.right_path, self.right_format);

        if !self.schema_diffs.is_empty() {
            let _ = writeln!(out, "\nSchema differences ({}):", self.schema_diffs.len());
            for rec in &self.schema_diffs {
                let _ = writeln!(
                    out,
                    "  [{}] {}: {}",
                    rec.kind.as_str(),
                    rec.path,
                    rec.detail
                );
            }
        }

        if !self.variable_diffs.is_empty() {
            let _ = writeln!(
                out,
                "\nVariable comparison ({}):",
                self.variable_diffs.len()
            );
            for var in &self.variable_diffs {
                let mark = if var.n_differing == 0 { "OK" } else { "DIFF" };
                let _ = writeln!(
                    out,
                    "  [{mark}] {}: differing={}/{} mask={} max_abs={} max_rel={} max_ulp={} rmse={} worst_index={:?}",
                    var.name,
                    var.n_differing,
                    var.n_compared,
                    var.n_mask_mismatch,
                    fmt_opt_f64(var.max_abs_diff),
                    fmt_opt_f64(var.max_rel_diff),
                    fmt_opt_u64(var.max_ulp),
                    fmt_opt_f64(var.rmse),
                    var.worst_index,
                );
                for sample in &var.samples {
                    let _ = writeln!(
                        out,
                        "      idx={:?} reason={} left={} right={} abs={} ulp={}",
                        sample.index,
                        sample.reason.as_str(),
                        sample.left,
                        sample.right,
                        fmt_opt_f64(sample.abs_diff),
                        fmt_opt_u64(sample.ulp),
                    );
                }
            }
        }

        out
    }

    /// Render a machine-readable strict RFC 8259 JSON report.
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.ch('{');
        let mut first = true;
        w.kv_str(&mut first, "left_path", &self.left_path);
        w.kv_str(&mut first, "right_path", &self.right_path);
        w.kv_str(&mut first, "left_format", &self.left_format);
        w.kv_str(&mut first, "right_format", &self.right_format);
        w.kv_bool(&mut first, "identical", self.identical);
        w.kv_bool(&mut first, "truncated", self.truncated);
        w.kv_usize(
            &mut first,
            "exit_code",
            usize::try_from(self.exit_code()).unwrap_or(1),
        );

        w.key(&mut first, "schema_diffs");
        w.ch('[');
        for (i, rec) in self.schema_diffs.iter().enumerate() {
            if i > 0 {
                w.ch(',');
            }
            write_schema_diff(&mut w, rec);
        }
        w.ch(']');

        w.key(&mut first, "variable_diffs");
        w.ch('[');
        for (i, var) in self.variable_diffs.iter().enumerate() {
            if i > 0 {
                w.ch(',');
            }
            write_var_diff(&mut w, var);
        }
        w.ch(']');
        w.ch('}');
        w.into_string()
    }
}

fn fmt_opt_f64(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{v:.6e}"),
        None => "-".to_string(),
    }
}

fn fmt_opt_u64(val: Option<u64>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "-".to_string(),
    }
}

fn write_schema_diff(w: &mut JsonWriter, rec: &SchemaDiffRecord) {
    w.ch('{');
    let mut f = true;
    w.kv_str(&mut f, "kind", rec.kind.as_str());
    w.kv_str(&mut f, "path", &rec.path);
    w.kv_str(&mut f, "detail", &rec.detail);
    w.kv_opt_str(&mut f, "left", rec.left.as_deref());
    w.kv_opt_str(&mut f, "right", rec.right.as_deref());
    w.ch('}');
}

fn write_sample(w: &mut JsonWriter, sample: &DiffSample) {
    w.ch('{');
    let mut f = true;
    w.key(&mut f, "index");
    w.u64_slice(&sample.index);
    w.kv_str(&mut f, "left", &sample.left);
    w.kv_str(&mut f, "right", &sample.right);
    w.kv_opt_f64(&mut f, "abs_diff", sample.abs_diff);
    w.kv_opt_f64(&mut f, "rel_diff", sample.rel_diff);
    w.kv_opt_u64(&mut f, "ulp", sample.ulp);
    w.kv_str(&mut f, "reason", sample.reason.as_str());
    w.ch('}');
}

fn write_var_diff(w: &mut JsonWriter, var: &VariableDiffStats) {
    w.ch('{');
    let mut f = true;
    w.kv_str(&mut f, "name", &var.name);
    w.kv_str(&mut f, "left_dtype", &var.left_dtype);
    w.kv_str(&mut f, "right_dtype", &var.right_dtype);
    w.key(&mut f, "shape");
    w.u64_slice(&var.shape);
    w.kv_u64(&mut f, "n_elements", var.n_elements);
    w.kv_u64(&mut f, "n_compared", var.n_compared);
    w.kv_u64(&mut f, "n_differing", var.n_differing);
    w.kv_u64(&mut f, "n_mask_mismatch", var.n_mask_mismatch);
    w.kv_u64(&mut f, "n_fill_mismatch", var.n_fill_mismatch);
    w.kv_u64(&mut f, "n_nan_mismatch", var.n_nan_mismatch);
    w.kv_u64(&mut f, "n_inf_mismatch", var.n_inf_mismatch);
    w.kv_opt_f64(&mut f, "min_diff", var.min_diff);
    w.kv_opt_f64(&mut f, "max_diff", var.max_diff);
    w.kv_opt_f64(&mut f, "max_abs_diff", var.max_abs_diff);
    w.kv_opt_f64(&mut f, "max_rel_diff", var.max_rel_diff);
    w.kv_opt_u64(&mut f, "max_ulp", var.max_ulp);
    w.kv_opt_f64(&mut f, "mean_abs_diff", var.mean_abs_diff);
    w.kv_opt_f64(&mut f, "rmse", var.rmse);
    w.kv_opt_str(
        &mut f,
        "exact_int_max_abs",
        var.exact_int_max_abs.map(|v| v.to_string()).as_deref(),
    );
    w.key(&mut f, "worst_index");
    match &var.worst_index {
        Some(idx) => w.u64_slice(idx),
        None => w.raw("null"),
    }
    w.kv_bool(&mut f, "truncated", var.truncated);
    w.key(&mut f, "samples");
    w.ch('[');
    for (i, s) in var.samples.iter().enumerate() {
        if i > 0 {
            w.ch(',');
        }
        write_sample(w, s);
    }
    w.ch(']');
    w.ch('}');
}
