"""CF-1.8–1.13 and ACDD-1.3 archival compliance linter and structural validator.

Extends the pure-Rust ``lint_cf`` and ``scan_file`` engines with typed rule
configuration (zero hidden hardcoded tunables), ``cell_measures`` / ``bounds`` /
``axis`` / ``positive`` / packing / time-calendar archival checks, ACDD-1.3
global metadata completeness, and one-call ``validate_archival`` combining
structural HDF5/Classic hygiene with CF/ACDD semantic checks.
"""

from __future__ import annotations

import datetime as _dt
import importlib
import importlib.util
import json
import math
import numbers
import os
import re
import struct
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "error": 2}
_SARIF_LEVEL: dict[str, str] = {"info": "note", "warning": "warning", "error": "error"}
_INT_DTYPES = frozenset({"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"})
_FLOAT_DTYPES = frozenset({"f2", "f4", "f8"})
_NUMERIC_DTYPES = _INT_DTYPES | _FLOAT_DTYPES
_ISO_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_EPOCH_YEAR_RE = re.compile(r"\bsince\s+(-?\d{1,6})-(\d{1,2})-(\d{1,2})", re.IGNORECASE)
_NC_PROPS_RE = re.compile(r"^[A-Za-z0-9_.,=+\-/ ]+$")
_SANITIZATION_REGEX = re.compile(
    r"(?:^|[\s=:,\"'])(?:/(?:Users|Volumes|home|root|data\d+)/|[A-Za-z]:\\Users\\)"
)


def _normalize_severity(value: str, field_name: str) -> str:
    norm = str(value).strip().lower()
    if norm not in _SEVERITY_RANK:
        raise ValueError(f"{field_name} must be 'info', 'warning', or 'error'; got {value!r}")
    return norm


def _normalize_str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{field_name} must be a sequence of strings, got {type(raw).__name__}")
    return tuple(str(item) for item in raw)


@dataclass(frozen=True)
class AcddConfig:
    """Typed configuration for ACDD-1.3 global metadata completeness and range checks."""

    enabled: bool = True
    required_attrs: tuple[str, ...] = ()
    highly_recommended_attrs: tuple[str, ...] = ("title", "summary", "keywords")
    recommended_attrs: tuple[str, ...] = (
        "id",
        "naming_authority",
        "history",
        "source",
        "processing_level",
        "institution",
        "license",
        "date_created",
        "creator_name",
        "standard_name_vocabulary",
        "time_coverage_start",
        "time_coverage_end",
        "geospatial_lat_min",
        "geospatial_lat_max",
        "geospatial_lon_min",
        "geospatial_lon_max",
    )
    iso_date_attrs: tuple[str, ...] = (
        "date_created",
        "date_modified",
        "date_issued",
        "time_coverage_start",
        "time_coverage_end",
    )
    lat_bounds_range: tuple[float, float] = (-90.0, 90.0)
    lon_bounds_range: tuple[float, float] = (-180.0, 360.0)
    highly_recommended_severity: str = "warning"
    missing_severity: str = "info"

    def __post_init__(self) -> None:
        _normalize_severity(self.highly_recommended_severity, "highly_recommended_severity")
        _normalize_severity(self.missing_severity, "missing_severity")
        if len(self.lat_bounds_range) != 2 or self.lat_bounds_range[0] > self.lat_bounds_range[1]:
            raise ValueError(f"invalid lat_bounds_range: {self.lat_bounds_range!r}")
        if len(self.lon_bounds_range) != 2 or self.lon_bounds_range[0] > self.lon_bounds_range[1]:
            raise ValueError(f"invalid lon_bounds_range: {self.lon_bounds_range!r}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> AcddConfig:
        """Build an :class:`AcddConfig` from a mapping of overrides."""
        defaults = cls()
        lat_raw = mapping.get("lat_bounds_range", defaults.lat_bounds_range)
        lon_raw = mapping.get("lon_bounds_range", defaults.lon_bounds_range)
        return cls(
            enabled=bool(mapping.get("enabled", defaults.enabled)),
            required_attrs=_normalize_str_tuple(
                mapping.get("required_attrs", defaults.required_attrs), "required_attrs"
            ),
            highly_recommended_attrs=_normalize_str_tuple(
                mapping.get("highly_recommended_attrs", defaults.highly_recommended_attrs),
                "highly_recommended_attrs",
            ),
            recommended_attrs=_normalize_str_tuple(
                mapping.get("recommended_attrs", defaults.recommended_attrs),
                "recommended_attrs",
            ),
            iso_date_attrs=_normalize_str_tuple(
                mapping.get("iso_date_attrs", defaults.iso_date_attrs), "iso_date_attrs"
            ),
            lat_bounds_range=(float(lat_raw[0]), float(lat_raw[1])),
            lon_bounds_range=(float(lon_raw[0]), float(lon_raw[1])),
            highly_recommended_severity=_normalize_severity(
                mapping.get("highly_recommended_severity", defaults.highly_recommended_severity),
                "highly_recommended_severity",
            ),
            missing_severity=_normalize_severity(
                mapping.get("missing_severity", defaults.missing_severity),
                "missing_severity",
            ),
        )

    def replace(self, **changes: Any) -> AcddConfig:
        """Return a modified copy of this configuration."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CfLintConfig:
    """Typed rule configuration for CF-1.8–1.13 and ACDD archival linting."""

    cf_version: str | None = None
    min_archival_cf_version: tuple[int, int] = (1, 8)
    max_cf_version: tuple[int, int] = (1, 13)
    strict: bool = False
    check_coord_monotonic: bool = False
    check_bounds_values: bool = False
    check_recommended_metadata: bool = True
    check_standard_names: bool = True
    standard_name_table_xml: str | None = None
    require_variable_description: bool = True
    require_coord_no_fill: bool = True
    require_explicit_time_calendar: bool = True
    allowed_axis_values: tuple[str, ...] = ("X", "Y", "Z", "T")
    allowed_positive_values: tuple[str, ...] = ("up", "down")
    allowed_cell_measures: tuple[str, ...] = ("area", "volume")
    cell_measures_units: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("area", ("m2", "m^2", "m**2", "km2", "km^2", "cm2", "cm^2")),
        ("volume", ("m3", "m^3", "m**3", "km3", "km^3", "cm3", "cm^3")),
    )
    allowed_calendars: tuple[str, ...] = (
        "standard",
        "gregorian",
        "proleptic_gregorian",
        "noleap",
        "365_day",
        "all_leap",
        "366_day",
        "360_day",
        "julian",
        "none",
        "utc",
        "tai",
    )
    ambiguous_time_units: tuple[str, ...] = ("month", "months", "year", "years", "yr", "yrs")
    max_coord_read_elements: int = 1_000_000
    acdd: AcddConfig = field(default_factory=AcddConfig)

    def __post_init__(self) -> None:
        if self.max_coord_read_elements < 1:
            raise ValueError(
                f"max_coord_read_elements must be >= 1, got {self.max_coord_read_elements}"
            )
        if len(self.min_archival_cf_version) != 2 or len(self.max_cf_version) != 2:
            raise ValueError("CF version bounds must be 2-tuples (major, minor)")
        if self.min_archival_cf_version > self.max_cf_version:
            raise ValueError("min_archival_cf_version must not exceed max_cf_version")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> CfLintConfig:
        """Build a :class:`CfLintConfig` from a dictionary of overrides."""
        defaults = cls()
        acdd_raw = mapping.get("acdd")
        acdd_cfg = (
            acdd_raw
            if isinstance(acdd_raw, AcddConfig)
            else AcddConfig.from_mapping(acdd_raw)
            if isinstance(acdd_raw, Mapping)
            else defaults.acdd
        )
        min_v = mapping.get("min_archival_cf_version", defaults.min_archival_cf_version)
        max_v = mapping.get("max_cf_version", defaults.max_cf_version)
        cm_units_raw = mapping.get("cell_measures_units", defaults.cell_measures_units)
        if isinstance(cm_units_raw, Mapping):
            cm_units = tuple(
                (str(k), _normalize_str_tuple(v, f"cell_measures_units[{k!r}]"))
                for k, v in cm_units_raw.items()
            )
        else:
            cm_units = tuple(
                (str(k), _normalize_str_tuple(v, f"cell_measures_units[{k!r}]"))
                for k, v in cm_units_raw
            )
        return cls(
            cf_version=mapping.get("cf_version", defaults.cf_version),
            min_archival_cf_version=(int(min_v[0]), int(min_v[1])),
            max_cf_version=(int(max_v[0]), int(max_v[1])),
            strict=bool(mapping.get("strict", defaults.strict)),
            check_coord_monotonic=bool(
                mapping.get("check_coord_monotonic", defaults.check_coord_monotonic)
            ),
            check_bounds_values=bool(
                mapping.get("check_bounds_values", defaults.check_bounds_values)
            ),
            check_recommended_metadata=bool(
                mapping.get("check_recommended_metadata", defaults.check_recommended_metadata)
            ),
            check_standard_names=bool(
                mapping.get("check_standard_names", defaults.check_standard_names)
            ),
            standard_name_table_xml=mapping.get(
                "standard_name_table_xml", defaults.standard_name_table_xml
            ),
            require_variable_description=bool(
                mapping.get("require_variable_description", defaults.require_variable_description)
            ),
            require_coord_no_fill=bool(
                mapping.get("require_coord_no_fill", defaults.require_coord_no_fill)
            ),
            require_explicit_time_calendar=bool(
                mapping.get(
                    "require_explicit_time_calendar", defaults.require_explicit_time_calendar
                )
            ),
            allowed_axis_values=_normalize_str_tuple(
                mapping.get("allowed_axis_values", defaults.allowed_axis_values),
                "allowed_axis_values",
            ),
            allowed_positive_values=_normalize_str_tuple(
                mapping.get("allowed_positive_values", defaults.allowed_positive_values),
                "allowed_positive_values",
            ),
            allowed_cell_measures=_normalize_str_tuple(
                mapping.get("allowed_cell_measures", defaults.allowed_cell_measures),
                "allowed_cell_measures",
            ),
            cell_measures_units=cm_units,
            allowed_calendars=_normalize_str_tuple(
                mapping.get("allowed_calendars", defaults.allowed_calendars),
                "allowed_calendars",
            ),
            ambiguous_time_units=_normalize_str_tuple(
                mapping.get("ambiguous_time_units", defaults.ambiguous_time_units),
                "ambiguous_time_units",
            ),
            max_coord_read_elements=int(
                mapping.get("max_coord_read_elements", defaults.max_coord_read_elements)
            ),
            acdd=acdd_cfg,
        )

    def replace(self, **changes: Any) -> CfLintConfig:
        """Return a modified copy of this configuration."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ArchivalValidationConfig:
    """Typed configuration for combined structural + CF/ACDD archival validation."""

    verify_decompress: bool = True
    max_chunk_bytes: int | None = None
    check_hdf5_structure: bool = True
    require_nc_properties_clean: bool = True
    require_sanitized_metadata: bool = True
    check_dimension_scales: bool = True
    lint: CfLintConfig = field(default_factory=CfLintConfig)

    def __post_init__(self) -> None:
        if self.max_chunk_bytes is not None and self.max_chunk_bytes < 1:
            raise ValueError(f"max_chunk_bytes must be >= 1, got {self.max_chunk_bytes}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ArchivalValidationConfig:
        """Build an :class:`ArchivalValidationConfig` from a dictionary."""
        defaults = cls()
        lint_raw = mapping.get("lint")
        lint_cfg = (
            lint_raw
            if isinstance(lint_raw, CfLintConfig)
            else CfLintConfig.from_mapping(lint_raw)
            if isinstance(lint_raw, Mapping)
            else defaults.lint
        )
        max_cb = mapping.get("max_chunk_bytes", defaults.max_chunk_bytes)
        return cls(
            verify_decompress=bool(mapping.get("verify_decompress", defaults.verify_decompress)),
            max_chunk_bytes=int(max_cb) if max_cb is not None else None,
            check_hdf5_structure=bool(
                mapping.get("check_hdf5_structure", defaults.check_hdf5_structure)
            ),
            require_nc_properties_clean=bool(
                mapping.get("require_nc_properties_clean", defaults.require_nc_properties_clean)
            ),
            require_sanitized_metadata=bool(
                mapping.get("require_sanitized_metadata", defaults.require_sanitized_metadata)
            ),
            check_dimension_scales=bool(
                mapping.get("check_dimension_scales", defaults.check_dimension_scales)
            ),
            lint=lint_cfg,
        )

    def replace(self, **changes: Any) -> ArchivalValidationConfig:
        """Return a modified copy of this configuration."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LintDiagnostic:
    """One structured compliance or structural finding."""

    rule_id: str
    cf_min_version: str
    severity: str
    location: dict[str, Any]
    message: str
    suggestion: str | None = None
    source: str = "cflint-py"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "cf_min_version": self.cf_min_version,
            "severity": self.severity,
            "location": dict(self.location),
            "message": self.message,
            "suggestion": self.suggestion,
            "source": self.source,
        }


def _make_location(
    file_label: str | None,
    group: str,
    variable: str | None = None,
    attribute: str | None = None,
) -> dict[str, Any]:
    loc_path = group if group else "/"
    if variable is not None:
        loc_path = f"{loc_path.rstrip('/')}/{variable}"
    if attribute is not None:
        loc_path = f"{loc_path}@{attribute}"
    return {
        "file": file_label,
        "group": group,
        "variable": variable,
        "attribute": attribute,
        "path": loc_path,
    }


def _diagnostics_to_sarif(
    tool_name: str,
    file_label: str | None,
    diagnostics: tuple[LintDiagnostic, ...],
) -> str:
    rules_by_id: dict[str, LintDiagnostic] = {}
    for diag in diagnostics:
        rules_by_id.setdefault(diag.rule_id, diag)
    rules = [
        {
            "id": rule_id,
            "defaultConfiguration": {"level": _SARIF_LEVEL.get(sample.severity, "warning")},
            "shortDescription": {"text": sample.message},
        }
        for rule_id, sample in sorted(rules_by_id.items())
    ]
    results = []
    for diag in diagnostics:
        text = (
            f"{diag.message} Suggestion: {diag.suggestion}" if diag.suggestion else diag.message
        )
        loc_entry: dict[str, Any] = {
            "logicalLocations": [
                {
                    "name": (
                        diag.location.get("attribute")
                        or diag.location.get("variable")
                        or diag.location.get("group")
                        or "/"
                    ),
                    "fullyQualifiedName": diag.location.get("path", "/"),
                    "kind": (
                        "attribute"
                        if diag.location.get("attribute")
                        else "variable"
                        if diag.location.get("variable")
                        else "group"
                    ),
                }
            ]
        }
        uri = diag.location.get("file") or file_label
        if uri:
            loc_entry["physicalLocation"] = {"artifactLocation": {"uri": uri}}
        results.append(
            {
                "ruleId": diag.rule_id,
                "level": _SARIF_LEVEL.get(diag.severity, "warning"),
                "message": {"text": text},
                "locations": [loc_entry],
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": tool_name,
                        "informationUri": "https://github.com/skyborn-org/netcdf-rust",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, allow_nan=False)


def _format_diagnostics_text(
    header: str,
    diagnostics: tuple[LintDiagnostic, ...],
) -> str:
    if not diagnostics:
        return f"{header}\nNo issues found.\n"
    grouped: dict[str, list[LintDiagnostic]] = {}
    for diag in diagnostics:
        grouped.setdefault(str(diag.location.get("path", "/")), []).append(diag)
    lines = [header]
    for loc_path in sorted(grouped):
        lines.append(f"\n  {loc_path}")
        for diag in grouped[loc_path]:
            lines.append(
                f"    [{diag.severity}] {diag.rule_id} (CF >= {diag.cf_min_version}): {diag.message}"
            )
            if diag.suggestion:
                lines.append(f"      suggestion: {diag.suggestion}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ArchivalCfReport:
    """Combined Rust + Python CF-1.8–1.13 / ACDD compliance report."""

    file: str | None
    cf_version: str
    declared_conventions: str | None
    diagnostics: tuple[LintDiagnostic, ...]
    acdd_summary: dict[str, Any]

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "info")

    def is_clean(self, strict: bool = False) -> bool:
        return self.error_count == 0 and (not strict or self.warning_count == 0)

    def exit_code(self, strict: bool = False) -> int:
        return 0 if self.is_clean(strict) else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "cf_version": self.cf_version,
            "declared_conventions": self.declared_conventions,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "acdd": dict(self.acdd_summary),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    def to_sarif(self) -> str:
        return _diagnostics_to_sarif("netcdf-rust-cflint-archival", self.file, self.diagnostics)

    def to_text(self) -> str:
        suffix = f" ({self.file})" if self.file else ""
        header = (
            f"CF-{self.cf_version} archival lint report: "
            f"{self.error_count} error(s), {self.warning_count} warning(s), {self.info_count} info{suffix}"
        )
        return _format_diagnostics_text(header, self.diagnostics)


@dataclass(frozen=True)
class ArchivalValidationReport:
    """Combined structural integrity + HDF5/Classic hygiene + CF/ACDD archival report."""

    path: str
    valid: bool
    exit_code: int
    integrity: dict[str, Any]
    structural: dict[str, Any]
    cf: dict[str, Any]
    acdd: dict[str, Any]
    diagnostics: tuple[LintDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "valid": self.valid,
            "exit_code": self.exit_code,
            "integrity": dict(self.integrity),
            "structural": dict(self.structural),
            "cf": dict(self.cf),
            "acdd": dict(self.acdd),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    def to_sarif(self) -> str:
        return _diagnostics_to_sarif("netcdf-rust-validate-archival", self.path, self.diagnostics)

    def to_text(self) -> str:
        status = "PASS" if self.valid else "FAIL"
        header = (
            f"Archival validation [{status}] ({self.path}): "
            f"integrity_exit={self.integrity.get('exit_code')} "
            f"structural_ok={self.structural.get('ok')} "
            f"cf_errors={self.cf.get('error_count', 0)} "
            f"cf_warnings={self.cf.get('warning_count', 0)}"
        )
        return _format_diagnostics_text(header, self.diagnostics)


def _parse_cf_version_tuple(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    m = re.search(r"\bCF-(\d+)\.(\d+)\b", raw, re.IGNORECASE)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def _attr_str(attrs: Mapping[str, Any], key: str) -> str | None:
    val = attrs.get(key)
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return None


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    dtype = getattr(val, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", None) == "b"


def _is_scalar_finite_number(val: Any) -> float | None:
    if _is_bool_like(val) or val is None or isinstance(val, (str, bytes)):
        return None
    if isinstance(val, numbers.Real):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if hasattr(val, "tolist"):
        return _is_scalar_finite_number(val.tolist())
    if isinstance(val, (list, tuple)) and len(val) == 1:
        return _is_scalar_finite_number(val[0])
    return None


def _flatten_numeric(val: Any) -> list[float]:
    if _is_bool_like(val) or val is None or isinstance(val, (str, bytes)):
        return []
    if isinstance(val, numbers.Real):
        return [float(val)]
    if isinstance(val, (list, tuple)):
        out: list[float] = []
        for item in val:
            out.extend(_flatten_numeric(item))
        return out
    if hasattr(val, "tolist"):
        return _flatten_numeric(val.tolist())
    return []


def _parse_iso_datetime(raw: str) -> _dt.datetime | None:
    text = raw.strip()
    if not _ISO_DATE_RE.match(text):
        return None
    norm = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = _dt.datetime.fromisoformat(norm)
    except ValueError:
        try:
            d = _dt.date.fromisoformat(text)
        except ValueError:
            return None
        return _dt.datetime(d.year, d.month, d.day, tzinfo=_dt.timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _check_acdd_metadata(
    root_attrs: Mapping[str, Any],
    file_label: str | None,
    cfg: AcddConfig,
) -> tuple[list[LintDiagnostic], dict[str, Any]]:
    if not cfg.enabled:
        return [], {"enabled": False, "present": [], "missing_recommended": []}

    diags: list[LintDiagnostic] = []
    present: list[str] = []
    missing_req: list[str] = []
    missing_hi: list[str] = []
    missing_rec: list[str] = []

    def _has_nonempty(name: str) -> bool:
        if name not in root_attrs:
            return False
        val = root_attrs[name]
        if isinstance(val, str):
            return bool(val.strip())
        return val is not None

    for attr_name in cfg.required_attrs:
        if _has_nonempty(attr_name):
            present.append(attr_name)
        else:
            missing_req.append(attr_name)
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-META-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, "/", None, attr_name),
                    message=f"required ACDD global attribute '{attr_name}' is missing or empty",
                    suggestion=f"set global attribute '{attr_name}'",
                    source="acdd",
                )
            )

    for attr_name in cfg.highly_recommended_attrs:
        if _has_nonempty(attr_name):
            present.append(attr_name)
        else:
            missing_hi.append(attr_name)
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-META-001",
                    cf_min_version="1.8",
                    severity=cfg.highly_recommended_severity,
                    location=_make_location(file_label, "/", None, attr_name),
                    message=f"highly recommended ACDD global attribute '{attr_name}' is missing or empty",
                    suggestion=f"set global attribute '{attr_name}' for archival discoverability",
                    source="acdd",
                )
            )

    for attr_name in cfg.recommended_attrs:
        if _has_nonempty(attr_name):
            present.append(attr_name)
        else:
            missing_rec.append(attr_name)
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-META-002",
                    cf_min_version="1.8",
                    severity=cfg.missing_severity,
                    location=_make_location(file_label, "/", None, attr_name),
                    message=f"recommended ACDD global attribute '{attr_name}' is missing",
                    suggestion=f"consider adding ACDD attribute '{attr_name}'",
                    source="acdd",
                )
            )

    parsed_dates: dict[str, _dt.datetime] = {}
    for attr_name in cfg.iso_date_attrs:
        raw_val = _attr_str(root_attrs, attr_name)
        if raw_val is None:
            continue
        parsed = _parse_iso_datetime(raw_val)
        if parsed is None:
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-TIME-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, "/", None, attr_name),
                    message=f"ACDD timestamp '{attr_name}' ({raw_val!r}) is not valid ISO-8601",
                    suggestion="format timestamp as 'YYYY-MM-DDTHH:MM:SSZ'",
                    source="acdd",
                )
            )
        else:
            parsed_dates[attr_name] = parsed

    if "time_coverage_start" in parsed_dates and "time_coverage_end" in parsed_dates:
        if parsed_dates["time_coverage_start"] > parsed_dates["time_coverage_end"]:
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-TIME-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, "/", None, "time_coverage_start"),
                    message="'time_coverage_start' exceeds 'time_coverage_end'",
                    suggestion="ensure time_coverage_start <= time_coverage_end",
                    source="acdd",
                )
            )

    _check_acdd_geo_bounds(root_attrs, file_label, cfg, diags)

    total_tracked = len(
        set(cfg.required_attrs) | set(cfg.highly_recommended_attrs) | set(cfg.recommended_attrs)
    )
    unique_present = sorted(set(present))
    summary = {
        "enabled": True,
        "present_count": len(unique_present),
        "tracked_count": total_tracked,
        "completeness_ratio": round(len(unique_present) / max(total_tracked, 1), 4),
        "missing_required": missing_req,
        "missing_highly_recommended": missing_hi,
        "missing_recommended": missing_rec,
    }
    return diags, summary


def _check_acdd_geo_bounds(
    root_attrs: Mapping[str, Any],
    file_label: str | None,
    cfg: AcddConfig,
    diags: list[LintDiagnostic],
) -> None:
    pairs = (
        ("geospatial_lat_min", "geospatial_lat_max", cfg.lat_bounds_range),
        ("geospatial_lon_min", "geospatial_lon_max", cfg.lon_bounds_range),
    )
    for min_key, max_key, valid_range in pairs:
        lo_val = root_attrs.get(min_key)
        hi_val = root_attrs.get(max_key)
        lo_num = _is_scalar_finite_number(lo_val) if min_key in root_attrs else None
        hi_num = _is_scalar_finite_number(hi_val) if max_key in root_attrs else None
        for key, raw, num in ((min_key, lo_val, lo_num), (max_key, hi_val, hi_num)):
            if key in root_attrs and num is None:
                diags.append(
                    LintDiagnostic(
                        rule_id="ACDD-GEO-001",
                        cf_min_version="1.8",
                        severity="error",
                        location=_make_location(file_label, "/", None, key),
                        message=f"ACDD attribute '{key}' must be a finite scalar number, got {raw!r}",
                        source="acdd",
                    )
                )
            elif num is not None and not (valid_range[0] <= num <= valid_range[1]):
                diags.append(
                    LintDiagnostic(
                        rule_id="ACDD-GEO-001",
                        cf_min_version="1.8",
                        severity="error",
                        location=_make_location(file_label, "/", None, key),
                        message=f"ACDD attribute '{key}'={num} is outside [{valid_range[0]}, {valid_range[1]}]",
                        source="acdd",
                    )
                )
        if lo_num is not None and hi_num is not None and lo_num > hi_num:
            diags.append(
                LintDiagnostic(
                    rule_id="ACDD-GEO-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, "/", None, min_key),
                    message=f"'{min_key}' ({lo_num}) exceeds '{max_key}' ({hi_num})",
                    source="acdd",
                )
            )


def _parse_cell_measures(raw: str) -> list[tuple[str, str]] | None:
    tokens = raw.strip().split()
    if not tokens or len(tokens) % 2 != 0:
        return None
    pairs: list[tuple[str, str]] = []
    for idx in range(0, len(tokens), 2):
        key_tok = tokens[idx]
        var_tok = tokens[idx + 1]
        if not key_tok.endswith(":") or len(key_tok) <= 1 or var_tok.endswith(":"):
            return None
        pairs.append((key_tok[:-1], var_tok))
    return pairs


def _resolve_var_in_ancestors(
    groups_by_path: Mapping[str, dict[str, Any]],
    group_path: str,
    var_name: str,
) -> tuple[str, dict[str, Any]] | None:
    cur = group_path or "/"
    while True:
        grp = groups_by_path.get(cur)
        if grp is not None and var_name in grp["vars"]:
            return cur, grp["vars"][var_name]
        if cur == "/":
            return None
        parent = cur.rsplit("/", 1)[0]
        cur = parent if parent else "/"


def _infer_axis_role(vname: str, vdims: tuple[str, ...], vattrs: Mapping[str, Any]) -> str | None:
    axis_raw = _attr_str(vattrs, "axis")
    if axis_raw is not None:
        up = axis_raw.strip().upper()
        if up in {"X", "Y", "Z", "T"}:
            return up
    std = (_attr_str(vattrs, "standard_name") or "").strip().lower()
    units = (_attr_str(vattrs, "units") or "").strip().lower()
    if "since" in units.split() or std == "time":
        return "T"
    if std == "longitude" or "degrees_east" in units or "degree_east" in units:
        return "X"
    if std == "latitude" or "degrees_north" in units or "degree_north" in units:
        return "Y"
    if _attr_str(vattrs, "positive") is not None or std in {
        "altitude",
        "height",
        "depth",
        "air_pressure",
        "geopotential_height",
    }:
        return "Z"
    if len(vdims) == 1 and vname == vdims[0]:
        low = vname.lower()
        if low in {"time", "t"}:
            return "T"
        if low in {"lat", "latitude", "y"}:
            return "Y"
        if low in {"lon", "longitude", "x"}:
            return "X"
        if low in {"z", "lev", "level", "plev", "depth", "height"}:
            return "Z"
    return None


def _check_time_archival_rules(
    file_label: str | None,
    group_path: str,
    vname: str,
    vattrs: Mapping[str, Any],
    cfg: CfLintConfig,
    diags: list[LintDiagnostic],
) -> None:
    units = _attr_str(vattrs, "units")
    cal_raw = _attr_str(vattrs, "calendar")
    cal_norm = cal_raw.strip().lower() if cal_raw is not None else "standard"
    has_since = units is not None and any(tok.lower() == "since" for tok in units.split())

    if cal_raw is not None and cal_norm not in {c.lower() for c in cfg.allowed_calendars}:
        diags.append(
            LintDiagnostic(
                rule_id="CF-TIME-002",
                cf_min_version="1.8",
                severity="error",
                location=_make_location(file_label, group_path, vname, "calendar"),
                message=f"unsupported CF calendar '{cal_raw}'",
                suggestion=f"use one of {', '.join(cfg.allowed_calendars)}",
            )
        )

    if has_since and units is not None:
        unit_head = units.strip().split()[0].lower()
        if unit_head in {u.lower() for u in cfg.ambiguous_time_units} and cal_norm != "360_day":
            diags.append(
                LintDiagnostic(
                    rule_id="CF-TIME-006",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "units"),
                    message=(
                        f"ambiguous time unit '{unit_head}' in '{units}' is prohibited "
                        f"with calendar '{cal_norm}'"
                    ),
                    suggestion="use fixed SI/day units or CF-1.9 'calendar_months'/'calendar_years'",
                )
            )
        epoch_match = _EPOCH_YEAR_RE.search(units)
        if epoch_match:
            year = int(epoch_match.group(1))
            if year == 0 and cal_norm in {"standard", "gregorian", "julian"}:
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-TIME-005",
                        cf_min_version="1.8",
                        severity="error",
                        location=_make_location(file_label, group_path, vname, "units"),
                        message=f"year 0 in reference time '{units}' is invalid in '{cal_norm}' calendar",
                        suggestion="use a positive reference year or 'proleptic_gregorian' calendar",
                    )
                )
        if cfg.require_explicit_time_calendar and cal_raw is None:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-TIME-007",
                    cf_min_version="1.8",
                    severity="warning",
                    location=_make_location(file_label, group_path, vname, "calendar"),
                    message="time variable omits explicit 'calendar' attribute",
                    suggestion="set calendar = 'standard' or 'proleptic_gregorian' explicitly",
                )
            )


def _check_axis_and_positive_semantics(
    file_label: str | None,
    group_path: str,
    vname: str,
    vdims: tuple[str, ...],
    vattrs: Mapping[str, Any],
    cfg: CfLintConfig,
    diags: list[LintDiagnostic],
) -> None:
    axis_raw = _attr_str(vattrs, "axis")
    units_low = (_attr_str(vattrs, "units") or "").strip().lower()
    std_low = (_attr_str(vattrs, "standard_name") or "").strip().lower()
    if axis_raw is not None:
        trimmed = axis_raw.strip()
        if trimmed not in cfg.allowed_axis_values:
            if trimmed.upper() in cfg.allowed_axis_values:
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-COORD-004",
                        cf_min_version="1.8",
                        severity="warning",
                        location=_make_location(file_label, group_path, vname, "axis"),
                        message=f"axis attribute '{trimmed}' should be uppercase '{trimmed.upper()}'",
                        suggestion=f"set axis = '{trimmed.upper()}'",
                    )
                )
            else:
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-COORD-004",
                        cf_min_version="1.8",
                        severity="error",
                        location=_make_location(file_label, group_path, vname, "axis"),
                        message=f"invalid axis '{axis_raw}'; expected one of {cfg.allowed_axis_values}",
                    )
                )
        axis_up = trimmed.upper()
        if axis_up == "T" and "since" not in units_low.split() and std_low != "time":
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-008",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "axis"),
                    message="axis='T' requires CF reference time units ('<unit> since <epoch>') or standard_name='time'",
                )
            )
        if axis_up == "X" and (std_low == "latitude" or "degrees_north" in units_low):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-008",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "axis"),
                    message="axis='X' conflicts with latitude metadata",
                )
            )
        if axis_up == "Y" and (std_low == "longitude" or "degrees_east" in units_low):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-008",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "axis"),
                    message="axis='Y' conflicts with longitude metadata",
                )
            )

    pos_raw = _attr_str(vattrs, "positive")
    if pos_raw is not None:
        if pos_raw.strip().lower() not in {p.lower() for p in cfg.allowed_positive_values}:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-005",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "positive"),
                    message=f"invalid positive='{pos_raw}'; expected 'up' or 'down'",
                )
            )
        inferred = _infer_axis_role(vname, vdims, vattrs)
        if axis_raw is not None and axis_raw.strip().upper() != "Z":
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-009",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "positive"),
                    message=f"'positive' is only valid for vertical ('Z') coordinates, not axis={axis_raw!r}",
                )
            )
        elif inferred not in (None, "Z"):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-COORD-009",
                    cf_min_version="1.8",
                    severity="warning",
                    location=_make_location(file_label, group_path, vname, "positive"),
                    message=f"'positive' specified on non-vertical variable '{vname}'",
                )
            )


def _check_packing_and_fill_compat(
    handle: Any,
    file_label: str | None,
    group_path: str,
    vname: str,
    vdtype: str,
    vattrs: Mapping[str, Any],
    is_coord: bool,
    cfg: CfLintConfig,
    diags: list[LintDiagnostic],
) -> None:
    if is_coord and cfg.require_coord_no_fill:
        for attr_name in ("_FillValue", "missing_value"):
            if attr_name in vattrs:
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-COORD-006",
                        cf_min_version="1.8",
                        severity="error",
                        location=_make_location(file_label, group_path, vname, attr_name),
                        message=f"coordinate variable '{vname}' must not declare '{attr_name}'",
                        suggestion=f"remove '{attr_name}' from coordinate variable '{vname}'",
                    )
                )

    grp_arg = None if group_path == "/" else group_path.lstrip("/")
    sf_meta = (
        handle.attribute_metadata("scale_factor", var_name=vname, group_path=grp_arg)
        if "scale_factor" in vattrs
        else None
    )
    ao_meta = (
        handle.attribute_metadata("add_offset", var_name=vname, group_path=grp_arg)
        if "add_offset" in vattrs
        else None
    )
    if "scale_factor" in vattrs:
        sf_vals = _flatten_numeric(vattrs["scale_factor"])
        if len(sf_vals) != 1 or not math.isfinite(sf_vals[0]) or sf_vals[0] == 0.0:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-PACK-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "scale_factor"),
                    message="'scale_factor' must be a finite, non-zero scalar number",
                )
            )
        if vdtype in _INT_DTYPES and sf_meta and sf_meta.get("raw_type") in _INT_DTYPES:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-PACK-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "scale_factor"),
                    message=(
                        f"packed integer variable '{vname}' ({vdtype}) must use floating-point "
                        f"'scale_factor', got {sf_meta.get('raw_type')}"
                    ),
                )
            )
    if "add_offset" in vattrs:
        ao_vals = _flatten_numeric(vattrs["add_offset"])
        if len(ao_vals) != 1 or not math.isfinite(ao_vals[0]):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-PACK-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "add_offset"),
                    message="'add_offset' must be a finite scalar number",
                )
            )
        if vdtype in _INT_DTYPES and ao_meta and ao_meta.get("raw_type") in _INT_DTYPES:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-PACK-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "add_offset"),
                    message=(
                        f"packed integer variable '{vname}' ({vdtype}) must use floating-point "
                        f"'add_offset', got {ao_meta.get('raw_type')}"
                    ),
                )
            )

    if "_FillValue" in vattrs:
        fv_meta = handle.attribute_metadata("_FillValue", var_name=vname, group_path=grp_arg)
        raw_fv_type = fv_meta.get("raw_type") if fv_meta else None
        is_pack_mismatch = False
        if raw_fv_type:
            if vdtype == "object":
                # NC_STRING and UDT variables expose `vdtype == "object"` in schema v1;
                # flag only blatantly numeric _FillValue types here (Rust CF-FILL-001 checks exact UDTs).
                is_pack_mismatch = raw_fv_type in _NUMERIC_DTYPES
            elif raw_fv_type != vdtype:
                is_pack_mismatch = True
        if is_pack_mismatch:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-PACK-003",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "_FillValue"),
                    message=(
                        f"'_FillValue' on-disk dtype {raw_fv_type!r} does not match "
                        f"stored variable dtype {vdtype!r}"
                    ),
                )
            )
        fv_vals = _flatten_numeric(vattrs["_FillValue"])
        if len(fv_vals) == 1 and math.isfinite(fv_vals[0]):
            fv_num = fv_vals[0]
            lo: float | None = None
            hi: float | None = None
            if "valid_range" in vattrs:
                vr = _flatten_numeric(vattrs["valid_range"])
                if len(vr) == 2 and all(math.isfinite(x) for x in vr):
                    lo, hi = min(vr), max(vr)
            else:
                vmin = _flatten_numeric(vattrs.get("valid_min"))
                vmax = _flatten_numeric(vattrs.get("valid_max"))
                if len(vmin) == 1 and math.isfinite(vmin[0]):
                    lo = vmin[0]
                if len(vmax) == 1 and math.isfinite(vmax[0]):
                    hi = vmax[0]
            in_lo = lo is None or fv_num >= lo
            in_hi = hi is None or fv_num <= hi
            if (lo is not None or hi is not None) and in_lo and in_hi:
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-FILL-003",
                        cf_min_version="1.8",
                        severity="warning",
                        location=_make_location(file_label, group_path, vname, "_FillValue"),
                        message=(
                            f"'_FillValue' ({fv_num}) falls inside valid data range "
                            f"[{lo if lo is not None else '-inf'}, {hi if hi is not None else '+inf'}]"
                        ),
                        suggestion="choose a '_FillValue' outside [valid_min, valid_max]",
                    )
                )


def _check_bounds_and_cell_measures(
    handle: Any,
    file_label: str | None,
    group_path: str,
    vname: str,
    var_info: Mapping[str, Any],
    groups_by_path: Mapping[str, dict[str, Any]],
    cfg: CfLintConfig,
    diags: list[LintDiagnostic],
) -> None:
    vattrs = var_info["attrs"]
    vdims = var_info["dims"]
    for b_attr in ("bounds", "climatology"):
        bname = _attr_str(vattrs, b_attr)
        if not bname:
            continue
        resolved = _resolve_var_in_ancestors(groups_by_path, group_path, bname.strip())
        if resolved is None:
            continue
        b_grp, b_info = resolved
        b_attrs = b_info["attrs"]
        if "_FillValue" in b_attrs:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-BNDS-004",
                    cf_min_version="1.8",
                    severity="warning",
                    location=_make_location(file_label, b_grp, bname.strip(), "_FillValue"),
                    message=f"{b_attr} variable '{bname.strip()}' should not define '_FillValue'",
                )
            )
        parent_units = _attr_str(vattrs, "units")
        b_units = _attr_str(b_attrs, "units")
        if parent_units and b_units and b_units.strip() != parent_units.strip():
            diags.append(
                LintDiagnostic(
                    rule_id="CF-BNDS-004",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, b_grp, bname.strip(), "units"),
                    message=(
                        f"{b_attr} variable '{bname.strip()}' units {b_units!r} do not match "
                        f"coordinate units {parent_units!r}"
                    ),
                )
            )
        if cfg.check_bounds_values and len(var_info["shape"]) == 1 and len(b_info["shape"]) == 2:
            total = var_info["shape"][0]
            if 0 < total <= cfg.max_coord_read_elements and b_info["shape"] == (total, 2):
                _check_bounds_enclosure(
                    handle,
                    file_label,
                    group_path,
                    vname,
                    b_grp,
                    bname.strip(),
                    b_attr,
                    diags,
                )

    cm_raw = _attr_str(vattrs, "cell_measures")
    if cm_raw is None:
        return
    pairs = _parse_cell_measures(cm_raw)
    if pairs is None:
        diags.append(
            LintDiagnostic(
                rule_id="CF-MEAS-001",
                cf_min_version="1.8",
                severity="error",
                location=_make_location(file_label, group_path, vname, "cell_measures"),
                message=f"malformed 'cell_measures' syntax: {cm_raw!r}",
                suggestion="use 'area: <var_name>' or 'volume: <var_name>'",
            )
        )
        return

    unit_map = {k: {u.lower() for u in vals} for k, vals in cfg.cell_measures_units}
    for measure, target in pairs:
        m_low = measure.lower()
        if m_low not in {m.lower() for m in cfg.allowed_cell_measures}:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-MEAS-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "cell_measures"),
                    message=f"unsupported cell_measures type {measure!r}; expected {cfg.allowed_cell_measures}",
                )
            )
            continue
        resolved = _resolve_var_in_ancestors(groups_by_path, group_path, target)
        if resolved is None:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-MEAS-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "cell_measures"),
                    message=f"cell_measures '{measure}' references missing variable {target!r}",
                )
            )
            continue
        m_grp, m_info = resolved
        if not set(m_info["dims"]).issubset(set(vdims)):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-MEAS-003",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, "cell_measures"),
                    message=(
                        f"cell_measures variable {target!r} dims {m_info['dims']} are not a subset "
                        f"of '{vname}' dims {vdims}"
                    ),
                )
            )
        m_units = _attr_str(m_info["attrs"], "units")
        allowed_u = unit_map.get(m_low)
        if m_units is not None and allowed_u and m_units.strip().lower() not in allowed_u:
            diags.append(
                LintDiagnostic(
                    rule_id="CF-MEAS-003",
                    cf_min_version="1.8",
                    severity="warning",
                    location=_make_location(file_label, m_grp, target, "units"),
                    message=(
                        f"cell_measures '{measure}' variable {target!r} has unexpected units {m_units!r}"
                    ),
                )
            )


def _check_bounds_enclosure(
    handle: Any,
    file_label: str | None,
    group_path: str,
    vname: str,
    b_grp: str,
    bname: str,
    b_attr: str,
    diags: list[LintDiagnostic],
) -> None:
    c_grp_arg = None if group_path == "/" else group_path.lstrip("/")
    b_grp_arg = None if b_grp == "/" else b_grp.lstrip("/")
    c_vals = _flatten_numeric(handle.read_variable(vname, group_path=c_grp_arg))
    b_vals = _flatten_numeric(handle.read_variable(bname, group_path=b_grp_arg))
    if len(b_vals) != 2 * len(c_vals):
        return
    for idx, c in enumerate(c_vals):
        b0 = b_vals[2 * idx]
        b1 = b_vals[2 * idx + 1]
        if not (math.isfinite(c) and math.isfinite(b0) and math.isfinite(b1)):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-BNDS-005",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, b_attr),
                    message=f"non-finite value in '{vname}' or '{bname}' at index {idx}",
                )
            )
            return
        lo, hi = (b0, b1) if b0 <= b1 else (b1, b0)
        if not (lo <= c <= hi):
            diags.append(
                LintDiagnostic(
                    rule_id="CF-BNDS-005",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, group_path, vname, b_attr),
                    message=(
                        f"coordinate '{vname}'[{idx}]={c} lies outside {b_attr} [{lo}, {hi}]"
                    ),
                )
            )
            return


def _collect_group_metadata(handle: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    walked = handle.walk_groups_metadata(schema_version=1)
    groups_by_path: dict[str, dict[str, Any]] = {}
    root_attrs: dict[str, Any] = {}
    for gpath, dims_list, vars_list, attrs_dict, _children in walked:
        norm_g = gpath if gpath.startswith("/") else f"/{gpath}"
        var_map: dict[str, dict[str, Any]] = {}
        for vname, vdims, vshape, vdtype, vattrs, *_extra in vars_list:
            var_map[str(vname)] = {
                "name": str(vname),
                "dims": tuple(str(d) for d in vdims),
                "shape": tuple(int(s) for s in vshape),
                "dtype": str(vdtype),
                "attrs": dict(vattrs),
            }
        groups_by_path[norm_g] = {
            "dims": {str(d): (int(s), bool(u)) for d, s, u in dims_list},
            "vars": var_map,
            "attrs": dict(attrs_dict),
        }
        if norm_g == "/":
            root_attrs = dict(attrs_dict)
    return groups_by_path, root_attrs


def _run_python_cf_archival_rules(
    handle: Any,
    file_label: str | None,
    declared_conventions: str | None,
    cfg: CfLintConfig,
) -> tuple[list[LintDiagnostic], dict[str, Any]]:
    groups_by_path, root_attrs = _collect_group_metadata(handle)
    diags: list[LintDiagnostic] = []

    conv_ver = _parse_cf_version_tuple(declared_conventions)
    if conv_ver is not None and conv_ver < cfg.min_archival_cf_version:
        min_str = f"{cfg.min_archival_cf_version[0]}.{cfg.min_archival_cf_version[1]}"
        diags.append(
            LintDiagnostic(
                rule_id="CF-CONV-003",
                cf_min_version=min_str,
                severity="warning",
                location=_make_location(file_label, "/", None, "Conventions"),
                message=(
                    f"declared Conventions '{declared_conventions}' is older than archival "
                    f"profile floor CF-{min_str}"
                ),
                suggestion=f"target Conventions = 'CF-{cfg.max_cf_version[0]}.{cfg.max_cf_version[1]}'",
            )
        )

    acdd_diags, acdd_summary = _check_acdd_metadata(root_attrs, file_label, cfg.acdd)
    diags.extend(acdd_diags)

    referenced_aux: set[tuple[str, str]] = set()
    for gpath, gdata in groups_by_path.items():
        for vinfo in gdata["vars"].values():
            vattrs = vinfo["attrs"]
            for key in ("bounds", "climatology", "grid_mapping", "quantization"):
                target = _attr_str(vattrs, key)
                if target:
                    res = _resolve_var_in_ancestors(groups_by_path, gpath, target.strip())
                    if res is not None:
                        referenced_aux.add((res[0], target.strip()))
            cm_raw = _attr_str(vattrs, "cell_measures")
            if cm_raw:
                cm_pairs = _parse_cell_measures(cm_raw) or []
                for _m, target in cm_pairs:
                    res = _resolve_var_in_ancestors(groups_by_path, gpath, target)
                    if res is not None:
                        referenced_aux.add((res[0], target))

    for gpath, gdata in groups_by_path.items():
        dim_names = set(gdata["dims"].keys())
        for vname, vinfo in gdata["vars"].items():
            vdims = vinfo["dims"]
            vattrs = vinfo["attrs"]
            vdtype = vinfo["dtype"]
            is_coord = len(vdims) == 1 and vname in dim_names

            _check_axis_and_positive_semantics(
                file_label, gpath, vname, vdims, vattrs, cfg, diags
            )
            axis_role = _infer_axis_role(vname, vdims, vattrs)
            if axis_role == "T" or (
                _attr_str(vattrs, "units")
                and any(t.lower() == "since" for t in (_attr_str(vattrs, "units") or "").split())
            ):
                _check_time_archival_rules(file_label, gpath, vname, vattrs, cfg, diags)

            _check_packing_and_fill_compat(
                handle, file_label, gpath, vname, vdtype, vattrs, is_coord, cfg, diags
            )
            _check_bounds_and_cell_measures(
                handle, file_label, gpath, vname, vinfo, groups_by_path, cfg, diags
            )

            # Axis uniqueness across a variable's coordinate variables.
            seen_axes: dict[str, str] = {}
            coord_candidates = list(vdims)
            coords_attr = _attr_str(vattrs, "coordinates")
            if coords_attr:
                coord_candidates.extend(coords_attr.split())
            for cname in coord_candidates:
                c_res = _resolve_var_in_ancestors(groups_by_path, gpath, cname)
                if c_res is None:
                    continue
                c_ax = _attr_str(c_res[1]["attrs"], "axis")
                if c_ax and c_ax.strip().upper() in cfg.allowed_axis_values:
                    ax_up = c_ax.strip().upper()
                    prev = seen_axes.get(ax_up)
                    if prev is not None and prev != cname:
                        diags.append(
                            LintDiagnostic(
                                rule_id="CF-COORD-007",
                                cf_min_version="1.8",
                                severity="error",
                                location=_make_location(file_label, gpath, vname, "coordinates"),
                                message=(
                                    f"variable '{vname}' has multiple coordinates ({prev!r}, {cname!r}) "
                                    f"with duplicate axis='{ax_up}'"
                                ),
                            )
                        )
                    else:
                        seen_axes[ax_up] = cname

            is_aux = (gpath, vname) in referenced_aux
            is_flag = "flag_values" in vattrs or "flag_masks" in vattrs
            if (
                cfg.require_variable_description
                and not is_coord
                and not is_aux
                and "standard_name" not in vattrs
                and "long_name" not in vattrs
            ):
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-STDNAME-004",
                        cf_min_version="1.8",
                        severity="warning",
                        location=_make_location(file_label, gpath, vname, None),
                        message=f"data variable '{vname}' has neither 'standard_name' nor 'long_name'",
                        suggestion="add 'standard_name' and/or 'long_name'",
                    )
                )
            if (
                not is_coord
                and not is_aux
                and not is_flag
                and vdtype in _NUMERIC_DTYPES
                and "units" not in vattrs
            ):
                diags.append(
                    LintDiagnostic(
                        rule_id="CF-META-002",
                        cf_min_version="1.8",
                        severity="info",
                        location=_make_location(file_label, gpath, vname, "units"),
                        message=f"numeric data variable '{vname}' omits 'units' attribute",
                        suggestion="set 'units' (use '1' for dimensionless quantities)",
                    )
                )

    return diags, acdd_summary


def _convert_rust_diagnostic(raw: Mapping[str, Any]) -> LintDiagnostic:
    loc = dict(raw.get("location") or {})
    return LintDiagnostic(
        rule_id=str(raw.get("rule_id", "CF-UNKNOWN")),
        cf_min_version=str(raw.get("cf_min_version", "1.0")),
        severity=str(raw.get("severity", "warning")),
        location=loc,
        message=str(raw.get("message", "")),
        suggestion=raw.get("suggestion"),
        source="rust-cflint",
    )


def _merge_diagnostics(items: list[LintDiagnostic]) -> tuple[LintDiagnostic, ...]:
    dedup: dict[tuple[str, str, str], LintDiagnostic] = {}
    for item in items:
        key = (
            item.rule_id,
            str(item.location.get("path", "/")),
            item.message,
        )
        existing = dedup.get(key)
        if existing is None or _SEVERITY_RANK.get(item.severity, 0) > _SEVERITY_RANK.get(
            existing.severity, 0
        ):
            dedup[key] = item
    return tuple(dedup.values())


def lint_cf_archival(
    path: str | os.PathLike[str],
    *,
    config: CfLintConfig | Mapping[str, Any] | None = None,
    security: Any = None,
) -> ArchivalCfReport:
    """Run CF-1.8–1.13 + ACDD-1.3 archival linting on a NetCDF file."""
    from ._netcdfrust_rs import NcFileHandle, lint_cf

    cfg = (
        config
        if isinstance(config, CfLintConfig)
        else CfLintConfig.from_mapping(config)
        if isinstance(config, Mapping)
        else CfLintConfig()
    )
    target = os.fspath(path)
    rust_rep = lint_cf(
        target,
        cf_version=cfg.cf_version,
        strict=cfg.strict,
        check_coord_monotonic=cfg.check_coord_monotonic,
        check_recommended_metadata=cfg.check_recommended_metadata,
        check_standard_names=cfg.check_standard_names,
        standard_name_table_xml=cfg.standard_name_table_xml,
        security=security,
    )
    rust_dict = json.loads(rust_rep.to_json())
    merged: list[LintDiagnostic] = [
        _convert_rust_diagnostic(item) for item in rust_dict.get("diagnostics", [])
    ]

    handle = NcFileHandle.open(target, security=security)
    try:
        py_diags, acdd_summary = _run_python_cf_archival_rules(
            handle,
            rust_dict.get("file", target),
            rust_dict.get("declared_conventions"),
            cfg,
        )
    finally:
        del handle

    merged.extend(py_diags)
    return ArchivalCfReport(
        file=rust_dict.get("file", target),
        cf_version=str(rust_dict.get("cf_version", cfg.cf_version or "1.12")),
        declared_conventions=rust_dict.get("declared_conventions"),
        diagnostics=_merge_diagnostics(merged),
        acdd_summary=acdd_summary,
    )


def _read_hdf5_eof_address(path: Path) -> tuple[int, int] | None:
    size = path.stat().st_size
    if size < 48:
        return None
    with path.open("rb") as fh:
        head = fh.read(min(size, 64))
    if head[:8] != _HDF5_MAGIC:
        return None
    ver = head[8]
    if ver in (0, 1):
        off_sz = head[13]
        eof_pos = 24 + off_sz * 2
    elif ver in (2, 3):
        off_sz = head[9]
        eof_pos = 12 + off_sz * 2
    else:
        return None
    if off_sz == 8 and eof_pos + 8 <= len(head):
        return ver, int(struct.unpack_from("<Q", head, eof_pos)[0])
    if off_sz == 4 and eof_pos + 4 <= len(head):
        return ver, int(struct.unpack_from("<I", head, eof_pos)[0])
    return None


def _inspect_hdf5_archival_hygiene(
    path: Path,
    cfg: ArchivalValidationConfig,
) -> tuple[dict[str, Any], list[LintDiagnostic]]:
    diags: list[LintDiagnostic] = []
    file_label = path.name
    sb_info = _read_hdf5_eof_address(path)
    is_hdf5 = sb_info is not None
    structural: dict[str, Any] = {
        "is_hdf5": is_hdf5,
        "superblock_version": sb_info[0] if sb_info else None,
        "eof_matches_size": None,
        "nc_properties": None,
        "scales_checked": False,
        "scales_ok": None,
    }
    if not is_hdf5:
        return structural, diags

    assert sb_info is not None
    physical_size = path.stat().st_size
    eof_ok = sb_info[1] == physical_size
    structural["eof_matches_size"] = eof_ok
    if not eof_ok:
        diags.append(
            LintDiagnostic(
                rule_id="STRUCT-HDF5-001",
                cf_min_version="1.8",
                severity="error",
                location=_make_location(file_label, "/", None, None),
                message=(
                    f"HDF5 superblock eof_address ({sb_info[1]}) != physical size ({physical_size})"
                ),
                source="structural",
            )
        )

    if importlib.util.find_spec("h5py") is not None:
        h5py = importlib.import_module("h5py")

        with h5py.File(path, "r") as hf:
            if "_NCProperties" in hf.attrs:
                raw_ncp = hf.attrs["_NCProperties"]
                ncp_str = (
                    raw_ncp.decode("utf-8", errors="replace")
                    if isinstance(raw_ncp, (bytes, bytearray))
                    else str(raw_ncp)
                )
                structural["nc_properties"] = ncp_str
                if cfg.require_nc_properties_clean and (
                    not _NC_PROPS_RE.match(ncp_str) or _SANITIZATION_REGEX.search(ncp_str)
                ):
                    diags.append(
                        LintDiagnostic(
                            rule_id="STRUCT-NC4-001",
                            cf_min_version="1.8",
                            severity="error",
                            location=_make_location(file_label, "/", None, "_NCProperties"),
                            message=f"unsanitized or malformed '_NCProperties': {ncp_str!r}",
                            source="structural",
                        )
                    )
            if cfg.check_dimension_scales:
                structural["scales_checked"] = True
                scales_ok = _verify_h5py_dimension_scales(hf, file_label, diags)
                structural["scales_ok"] = scales_ok

    return structural, diags


def _verify_h5py_dimension_scales(
    hf: Any,
    file_label: str,
    diags: list[LintDiagnostic],
) -> bool:
    h5py = importlib.import_module("h5py")

    ok = True

    def _visit(name: str, obj: Any) -> None:
        nonlocal ok
        if not isinstance(obj, h5py.Dataset):
            return
        if h5py.h5ds.is_scale(obj.id):
            return
        if "DIMENSION_LIST" not in obj.attrs:
            return
        dim_list = obj.attrs["DIMENSION_LIST"]
        if len(dim_list) != obj.ndim:
            ok = False
            diags.append(
                LintDiagnostic(
                    rule_id="STRUCT-HDF5-002",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(file_label, "/", name, "DIMENSION_LIST"),
                    message=(
                        f"DIMENSION_LIST length ({len(dim_list)}) != dataset rank ({obj.ndim})"
                    ),
                    source="structural",
                )
            )
            return
        for axis_idx, refs in enumerate(dim_list):
            for ref in refs:
                if not ref:
                    ok = False
                    diags.append(
                        LintDiagnostic(
                            rule_id="STRUCT-HDF5-002",
                            cf_min_version="1.8",
                            severity="error",
                            location=_make_location(file_label, "/", name, "DIMENSION_LIST"),
                            message=(
                                f"null HDF5 object reference in DIMENSION_LIST on axis {axis_idx}"
                            ),
                            source="structural",
                        )
                    )
                    continue
                try:
                    target = hf[ref]
                except (KeyError, ValueError, RuntimeError) as exc:
                    ok = False
                    diags.append(
                        LintDiagnostic(
                            rule_id="STRUCT-HDF5-002",
                            cf_min_version="1.8",
                            severity="error",
                            location=_make_location(file_label, "/", name, "DIMENSION_LIST"),
                            message=(
                                f"unresolvable DIMENSION_LIST reference on axis {axis_idx}: {exc}"
                            ),
                            source="structural",
                        )
                    )
                    continue
                if not h5py.h5ds.is_attached(obj.id, target.id, axis_idx):
                    ok = False
                    diags.append(
                        LintDiagnostic(
                            rule_id="STRUCT-HDF5-002",
                            cf_min_version="1.8",
                            severity="error",
                            location=_make_location(file_label, "/", name, "DIMENSION_LIST"),
                            message=(
                                f"broken DIMENSION_LIST <-> REFERENCE_LIST link on axis {axis_idx}"
                            ),
                            source="structural",
                        )
                    )

    hf.visititems(_visit)
    return ok


def _check_sanitized_attributes(
    handle: Any,
    file_label: str,
    diags: list[LintDiagnostic],
) -> bool:
    clean = True
    for gpath, _dims, vars_list, gattrs, _children in handle.walk_groups_metadata(schema_version=1):
        norm_g = gpath if gpath.startswith("/") else f"/{gpath}"
        for ak, av in gattrs.items():
            if isinstance(av, str) and _SANITIZATION_REGEX.search(av):
                clean = False
                diags.append(
                    LintDiagnostic(
                        rule_id="STRUCT-SANITIZE-001",
                        cf_min_version="1.8",
                        severity="warning",
                        location=_make_location(file_label, norm_g, None, str(ak)),
                        message=f"attribute '{ak}' appears to contain a local host path",
                        source="structural",
                    )
                )
        for vname, _vdims, _vshape, _vdtype, vattrs, *_extra in vars_list:
            for ak, av in vattrs.items():
                if isinstance(av, str) and _SANITIZATION_REGEX.search(av):
                    clean = False
                    diags.append(
                        LintDiagnostic(
                            rule_id="STRUCT-SANITIZE-001",
                            cf_min_version="1.8",
                            severity="warning",
                            location=_make_location(file_label, norm_g, str(vname), str(ak)),
                            message=f"variable attribute '{ak}' appears to contain a local host path",
                            source="structural",
                        )
                    )
    return clean


def validate_archival(
    path: str | os.PathLike[str],
    *,
    config: ArchivalValidationConfig | Mapping[str, Any] | None = None,
    security: Any = None,
) -> ArchivalValidationReport:
    """Run structural integrity, HDF5/NC4 hygiene, and CF/ACDD archival validation in one pass."""
    from ._netcdfrust_rs import NcFileHandle, scan_file

    cfg = (
        config
        if isinstance(config, ArchivalValidationConfig)
        else ArchivalValidationConfig.from_mapping(config)
        if isinstance(config, Mapping)
        else ArchivalValidationConfig()
    )
    target = os.fspath(path)
    target_path = Path(target)
    scan_raw = scan_file(
        target,
        verify_decompress=cfg.verify_decompress,
        max_chunk_bytes=cfg.max_chunk_bytes,
        security=security,
    )
    integrity_exit = int(scan_raw["exit_code"])
    integrity = json.loads(scan_raw["json"])
    integrity["exit_code"] = integrity_exit

    structural: dict[str, Any] = {
        "ok": integrity_exit == 0,
        "sanitized": True,
        "consistency_flags": integrity.get("consistency_flags"),
    }
    extra_diags: list[LintDiagnostic] = []

    if integrity_exit != 0:
        for ev in integrity.get("events", []):
            extra_diags.append(
                LintDiagnostic(
                    rule_id="STRUCT-INTEGRITY-001",
                    cf_min_version="1.8",
                    severity="error",
                    location=_make_location(target_path.name, "/", ev.get("variable"), None),
                    message=str(ev.get("message", "file integrity check failed")),
                    source="structural",
                )
            )
        return ArchivalValidationReport(
            path=target,
            valid=False,
            exit_code=1,
            integrity=integrity,
            structural=structural,
            cf={},
            acdd={},
            diagnostics=tuple(extra_diags),
        )

    if cfg.check_hdf5_structure:
        h5_struct, h5_diags = _inspect_hdf5_archival_hygiene(target_path, cfg)
        structural.update(h5_struct)
        extra_diags.extend(h5_diags)

    if cfg.require_sanitized_metadata:
        handle = NcFileHandle.open(target, security=security)
        try:
            sanitized = _check_sanitized_attributes(handle, target_path.name, extra_diags)
            structural["sanitized"] = sanitized
        finally:
            del handle

    cf_report = lint_cf_archival(target, config=cfg.lint, security=security)
    cf_dict = cf_report.to_dict()
    all_diags = _merge_diagnostics([*extra_diags, *cf_report.diagnostics])

    struct_errors = any(d.severity == "error" for d in extra_diags)
    struct_warnings = any(d.severity == "warning" for d in extra_diags)
    structural["ok"] = (
        integrity_exit == 0
        and not struct_errors
        and (not cfg.lint.strict or not struct_warnings)
    )
    cf_ok = cf_report.exit_code(cfg.lint.strict) == 0
    valid = bool(structural["ok"] and cf_ok)
    return ArchivalValidationReport(
        path=target,
        valid=valid,
        exit_code=0 if valid else 1,
        integrity=integrity,
        structural=structural,
        cf=cf_dict,
        acdd=dict(cf_report.acdd_summary),
        diagnostics=all_diags,
    )
