//! Text, strict RFC 8259 JSON, and OASIS SARIF 2.1.0 formatters for [`LintReport`].

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::cf::lint::{LintDiagnostic, LintReport};
use crate::json::JsonWriter;

impl LintReport {
    /// Render a human-readable summary grouped by dataset location.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "CF-{} lint report: {} error(s), {} warning(s), {} info{}",
            self.cf_version,
            self.error_count(),
            self.warning_count(),
            self.info_count(),
            self.file
                .as_deref()
                .map(|f| format!(" ({f})"))
                .unwrap_or_default(),
        );
        if self.diagnostics.is_empty() {
            out.push_str("No issues found.\n");
            return out;
        }
        let mut grouped: BTreeMap<String, Vec<&LintDiagnostic>> = BTreeMap::new();
        for diag in &self.diagnostics {
            grouped
                .entry(diag.location.qualified_name())
                .or_default()
                .push(diag);
        }
        for (loc, items) in grouped {
            let _ = writeln!(out, "\n  {loc}");
            for d in items {
                let _ = writeln!(
                    out,
                    "    [{}] {} (CF >= {}): {}",
                    d.severity, d.rule_id, d.cf_min_version, d.message
                );
                if let Some(s) = &d.suggestion {
                    let _ = writeln!(out, "      suggestion: {s}");
                }
            }
        }
        out
    }

    /// Render a strict RFC 8259 JSON compliance report.
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.ch('{');
        let mut first = true;
        w.kv_opt_str(&mut first, "file", self.file.as_deref());
        w.kv_str(&mut first, "cf_version", &self.cf_version.to_string());
        w.kv_opt_str(
            &mut first,
            "declared_conventions",
            self.declared_conventions.as_deref(),
        );
        w.kv_usize(&mut first, "error_count", self.error_count());
        w.kv_usize(&mut first, "warning_count", self.warning_count());
        w.kv_usize(&mut first, "info_count", self.info_count());
        w.key(&mut first, "diagnostics");
        w.ch('[');
        for (i, d) in self.diagnostics.iter().enumerate() {
            if i > 0 {
                w.ch(',');
            }
            write_json_diagnostic(&mut w, d);
        }
        w.ch(']');
        w.ch('}');
        w.into_string()
    }

    /// Render an OASIS SARIF 2.1.0 JSON document suitable for GitHub Code Scanning.
    pub fn to_sarif(&self) -> String {
        let mut w = JsonWriter::new();
        w.ch('{');
        let mut top = true;
        w.kv_str(
            &mut top,
            "$schema",
            "https://json.schemastore.org/sarif-2.1.0.json",
        );
        w.kv_str(&mut top, "version", "2.1.0");
        w.key(&mut top, "runs");
        w.ch('[');
        w.ch('{');
        let mut run = true;

        // Collect unique rule descriptors for `tool.driver.rules`.
        let mut rule_map: BTreeMap<&str, &LintDiagnostic> = BTreeMap::new();
        for d in &self.diagnostics {
            rule_map.entry(d.rule_id.as_str()).or_insert(d);
        }

        w.key(&mut run, "tool");
        w.ch('{');
        let mut tool = true;
        w.key(&mut tool, "driver");
        w.ch('{');
        let mut driver = true;
        w.kv_str(&mut driver, "name", "netcdf-rust-cf-lint");
        w.kv_str(&mut driver, "version", env!("CARGO_PKG_VERSION"));
        w.kv_str(
            &mut driver,
            "informationUri",
            "https://github.com/skyborn-org/netcdf-rust",
        );
        w.key(&mut driver, "rules");
        w.ch('[');
        for (i, (id, sample)) in rule_map.iter().enumerate() {
            if i > 0 {
                w.ch(',');
            }
            w.ch('{');
            let mut rf = true;
            w.kv_str(&mut rf, "id", id);
            w.key(&mut rf, "defaultConfiguration");
            w.ch('{');
            let mut dc = true;
            w.kv_str(&mut dc, "level", sample.severity.sarif_level());
            w.ch('}');
            w.key(&mut rf, "shortDescription");
            w.ch('{');
            let mut sd = true;
            w.kv_str(&mut sd, "text", &sample.message);
            w.ch('}');
            w.ch('}');
        }
        w.ch(']');
        w.ch('}');
        w.ch('}');

        w.key(&mut run, "results");
        w.ch('[');
        for (i, d) in self.diagnostics.iter().enumerate() {
            if i > 0 {
                w.ch(',');
            }
            write_sarif_result(&mut w, d, self.file.as_deref());
        }
        w.ch(']');
        w.ch('}');
        w.ch(']');
        w.ch('}');
        w.into_string()
    }
}

fn write_json_diagnostic(w: &mut JsonWriter, d: &LintDiagnostic) {
    w.ch('{');
    let mut f = true;
    w.kv_str(&mut f, "rule_id", &d.rule_id);
    w.kv_str(&mut f, "cf_min_version", &d.cf_min_version.to_string());
    w.kv_str(&mut f, "severity", d.severity.as_str());
    w.key(&mut f, "location");
    w.ch('{');
    let mut lf = true;
    w.kv_opt_str(&mut lf, "file", d.location.file.as_deref());
    w.kv_str(&mut lf, "group", &d.location.group);
    w.kv_opt_str(&mut lf, "variable", d.location.variable.as_deref());
    w.kv_opt_str(&mut lf, "attribute", d.location.attribute.as_deref());
    w.kv_str(&mut lf, "path", &d.location.qualified_name());
    w.ch('}');
    w.kv_str(&mut f, "message", &d.message);
    w.kv_opt_str(&mut f, "suggestion", d.suggestion.as_deref());
    w.ch('}');
}

fn write_sarif_result(w: &mut JsonWriter, d: &LintDiagnostic, fallback_file: Option<&str>) {
    w.ch('{');
    let mut f = true;
    w.kv_str(&mut f, "ruleId", &d.rule_id);
    w.kv_str(&mut f, "level", d.severity.sarif_level());
    w.key(&mut f, "message");
    w.ch('{');
    let mut mf = true;
    let text = match &d.suggestion {
        Some(s) => format!("{} Suggestion: {s}", d.message),
        None => d.message.clone(),
    };
    w.kv_str(&mut mf, "text", &text);
    w.ch('}');

    w.key(&mut f, "locations");
    w.ch('[');
    w.ch('{');
    let mut locf = true;
    if let Some(uri) = d.location.file.as_deref().or(fallback_file) {
        w.key(&mut locf, "physicalLocation");
        w.ch('{');
        let mut pl = true;
        w.key(&mut pl, "artifactLocation");
        w.ch('{');
        let mut al = true;
        w.kv_str(&mut al, "uri", uri);
        w.ch('}');
        w.ch('}');
    }
    w.key(&mut locf, "logicalLocations");
    w.ch('[');
    w.ch('{');
    let mut ll = true;
    let name = d
        .location
        .attribute
        .as_deref()
        .or(d.location.variable.as_deref())
        .unwrap_or(&d.location.group);
    w.kv_str(&mut ll, "name", name);
    w.kv_str(&mut ll, "fullyQualifiedName", &d.location.qualified_name());
    w.kv_str(&mut ll, "kind", d.location.kind());
    w.ch('}');
    w.ch(']');
    w.ch('}');
    w.ch(']');
    w.ch('}');
}
