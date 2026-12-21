//! Pure-Rust CF Conventions (1.0–1.13) compliance linter and rule engine.
//!
//! Reuses `netcdf-reader::cf` parsers (`axes`, `bounds`, `crs`, `dsg`,
//! `grids`, `time`) with zero runtime network calls and zero data-chunk reads
//! unless `check_coord_monotonic` is explicitly enabled.

mod report;
mod rules;
mod standard_names;
mod udunits;

pub use standard_names::StandardNameTable;
pub use udunits::{parse_unit, units_compatible, UnitDim};

use std::fmt;
use std::path::Path;

use crate::error::{Error, Result};
use crate::NcFile;

/// CF Conventions version profile (1.0 through 1.13).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CfVersion {
    pub major: u8,
    pub minor: u8,
}

impl Default for CfVersion {
    fn default() -> Self {
        Self::CF_1_12
    }
}

impl CfVersion {
    pub const CF_1_0: Self = Self { major: 1, minor: 0 };
    pub const CF_1_7: Self = Self { major: 1, minor: 7 };
    pub const CF_1_9: Self = Self { major: 1, minor: 9 };
    pub const CF_1_12: Self = Self {
        major: 1,
        minor: 12,
    };
    pub const CF_1_13: Self = Self {
        major: 1,
        minor: 13,
    };

    /// Parse a CF version string such as `"1.13"` or `"CF-1.13"`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let body = trimmed
            .strip_prefix("CF-")
            .or_else(|| trimmed.strip_prefix("cf-"))
            .unwrap_or(trimmed);
        let Some((maj_s, min_s)) = body.split_once('.') else {
            return Err(Error::InvalidData(format!(
                "invalid CF version '{raw}': expected '1.0'..'1.13'"
            )));
        };
        let major: u8 = maj_s
            .parse()
            .map_err(|_| Error::InvalidData(format!("invalid CF major version in '{raw}'")))?;
        let minor: u8 = min_s
            .parse()
            .map_err(|_| Error::InvalidData(format!("invalid CF minor version in '{raw}'")))?;
        if major != 1 || minor > 13 {
            return Err(Error::InvalidData(format!(
                "unsupported CF version '{raw}': supported range is 1.0..=1.13"
            )));
        }
        Ok(Self { major, minor })
    }
}

impl fmt::Display for CfVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Diagnostic severity matching OASIS SARIF 2.1.0 levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    Error,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }

    pub fn sarif_level(self) -> &'static str {
        match self {
            Self::Info => "note",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exact dataset location referenced by a [`LintDiagnostic`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintLocation {
    pub file: Option<String>,
    pub group: String,
    pub variable: Option<String>,
    pub attribute: Option<String>,
}

impl LintLocation {
    /// Human- and machine-readable qualified location string.
    pub fn qualified_name(&self) -> String {
        let mut s = if self.group.is_empty() {
            "/".to_string()
        } else {
            self.group.clone()
        };
        if let Some(var) = &self.variable {
            if !s.ends_with('/') {
                s.push('/');
            }
            s.push_str(var);
        }
        if let Some(attr) = &self.attribute {
            s.push('@');
            s.push_str(attr);
        }
        s
    }

    pub(crate) fn kind(&self) -> &'static str {
        if self.attribute.is_some() {
            "attribute"
        } else if self.variable.is_some() {
            "variable"
        } else {
            "group"
        }
    }
}

/// One compliance finding emitted by the CF rule engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintDiagnostic {
    pub rule_id: String,
    pub cf_min_version: CfVersion,
    pub severity: Severity,
    pub location: LintLocation,
    pub message: String,
    pub suggestion: Option<String>,
}

/// Configuration options for [`lint_cf`] and [`lint_cf_path`].
#[derive(Debug, Clone)]
pub struct LintOptions {
    /// Target CF version profile (`None` auto-detects from `Conventions`, defaulting to `1.12`).
    pub cf_version: Option<CfVersion>,
    /// Treat warnings as CI failures (exit code `1`).
    pub strict: bool,
    /// Read 1-D coordinate variable payloads to check strict monotonicity and uniqueness.
    /// When `false` (the default), zero reads occur inside variable data chunks.
    pub check_coord_monotonic: bool,
    /// Emit `Info` diagnostics for missing recommended global metadata attributes.
    pub check_recommended_metadata: bool,
    /// Validate `standard_name` syntax, lookup, and canonical unit compatibility.
    pub check_standard_names: bool,
    /// Optional caller-supplied CF Standard Name Table snapshot (authoritative offline check).
    /// When `None`, the built-in compact offline snapshot is used for unit checks and
    /// unknown names emit warnings instead of errors.
    pub standard_name_table: Option<StandardNameTable>,
    /// Optional display label for the file path in text/JSON/SARIF reports.
    pub file_label: Option<String>,
}

impl Default for LintOptions {
    fn default() -> Self {
        Self {
            cf_version: None,
            strict: false,
            check_coord_monotonic: false,
            check_recommended_metadata: true,
            check_standard_names: true,
            standard_name_table: None,
            file_label: None,
        }
    }
}

/// Complete CF compliance report produced by [`lint_cf`] or [`lint_cf_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintReport {
    pub file: Option<String>,
    pub cf_version: CfVersion,
    pub declared_conventions: Option<String>,
    pub diagnostics: Vec<LintDiagnostic>,
}

impl LintReport {
    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    }

    pub fn info_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Info)
            .count()
    }

    pub fn is_clean(&self, strict: bool) -> bool {
        self.error_count() == 0 && (!strict || self.warning_count() == 0)
    }

    /// CI exit code: `0` when clean (or warnings only without `strict`), `1` otherwise.
    pub fn exit_code(&self, strict: bool) -> i32 {
        if self.is_clean(strict) {
            0
        } else {
            1
        }
    }
}

/// Lint an already-opened NetCDF file against CF Conventions.
pub fn lint_cf(file: &NcFile, opts: &LintOptions) -> Result<LintReport> {
    rules::run_lint(file, opts)
}

/// Open a NetCDF file from disk with explicit [`crate::NcOpenOptions`] and lint it against CF Conventions.
pub fn lint_cf_path_with_options(
    path: impl AsRef<Path>,
    opts: &LintOptions,
    open_opts: crate::NcOpenOptions,
) -> Result<LintReport> {
    let p = path.as_ref();
    let file = NcFile::open_with_options(p, open_opts)?;
    let mut resolved = opts.clone();
    if resolved.file_label.is_none() {
        resolved.file_label = Some(p.display().to_string());
    }
    lint_cf(&file, &resolved)
}

/// Open a NetCDF file from disk and lint it against CF Conventions.
pub fn lint_cf_path(path: impl AsRef<Path>, opts: &LintOptions) -> Result<LintReport> {
    lint_cf_path_with_options(path, opts, crate::NcOpenOptions::default())
}
