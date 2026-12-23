"""Tests for CF-1.8–1.13 / ACDD-1.3 archival linting and combined structural validation."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust.cflint import (
    AcddConfig,
    ArchivalCfReport,
    ArchivalValidationConfig,
    ArchivalValidationReport,
    CfLintConfig,
    lint_cf_archival,
    validate_archival,
)


def _strict_json_loads(raw: str) -> dict:
    def _reject(token: str) -> None:
        raise AssertionError(f"non-RFC-8259 JSON constant: {token!r}")

    return json.loads(raw, parse_constant=_reject)


def _build_archival_dataset() -> dict:
    return {
        "dims": {"time": 2, "lat": 2, "lon": 2, "nv": 2},
        "attrs": {
            "Conventions": "CF-1.12 ACDD-1.3",
            "title": "Archival compliance fixture",
            "summary": "Synthetic CF-1.12 and ACDD-1.3 compliant dataset",
            "keywords": "air_temperature, climate",
            "id": "fixture-001",
            "naming_authority": "org.example",
            "history": "2026-01-01T00:00:00Z created",
            "source": "synthetic model",
            "processing_level": "Level 3",
            "institution": "Test Institute",
            "license": "CC-BY-4.0",
            "date_created": "2026-01-01T00:00:00Z",
            "creator_name": "Research Team",
            "standard_name_vocabulary": "CF Standard Name Table v86",
            "time_coverage_start": "2024-01-01T00:00:00Z",
            "time_coverage_end": "2024-01-01T06:00:00Z",
            "geospatial_lat_min": -30.0,
            "geospatial_lat_max": 30.0,
            "geospatial_lon_min": 0.0,
            "geospatial_lon_max": 180.0,
            "references": "https://example.org/spec",
            "comment": "clean archival fixture",
        },
        "vars": {
            "time": (
                ("time",),
                np.array([0.0, 6.0], dtype=np.float64),
                {
                    "standard_name": "time",
                    "units": "hours since 2024-01-01 00:00:00",
                    "calendar": "standard",
                    "axis": "T",
                },
            ),
            "lat": (
                ("lat",),
                np.array([-15.0, 15.0], dtype=np.float64),
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                    "axis": "Y",
                    "bounds": "lat_bnds",
                },
            ),
            "lat_bnds": (
                ("lat", "nv"),
                np.array([[-30.0, 0.0], [0.0, 30.0]], dtype=np.float64),
                {"units": "degrees_north"},
            ),
            "lon": (
                ("lon",),
                np.array([45.0, 135.0], dtype=np.float64),
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                    "axis": "X",
                },
            ),
            "cell_area": (
                ("lat", "lon"),
                np.full((2, 2), 1.0e10, dtype=np.float64),
                {"long_name": "Grid Cell Area", "units": "m2"},
            ),
            "tas": (
                ("time", "lat", "lon"),
                np.array([[[280.0, 281.0], [282.0, 283.0]], [[284.0, 285.0], [286.0, 287.0]]], dtype=np.float32),
                {
                    "standard_name": "air_temperature",
                    "long_name": "Near-Surface Air Temperature",
                    "units": "K",
                    "cell_measures": "area: cell_area",
                },
            ),
        },
    }


def test_cflint_config_roundtrip_and_validation() -> None:
    cfg = ArchivalValidationConfig.from_mapping(
        {
            "verify_decompress": True,
            "lint": {
                "cf_version": "1.12",
                "strict": True,
                "check_bounds_values": True,
                "acdd": {
                    "required_attrs": ["title", "institution"],
                    "highly_recommended_severity": "error",
                },
            },
        }
    )
    assert cfg.lint.cf_version == "1.12"
    assert cfg.lint.strict is True
    assert cfg.lint.acdd.required_attrs == ("title", "institution")
    d = cfg.to_dict()
    assert d["lint"]["check_bounds_values"] is True
    assert cfg.replace(check_hdf5_structure=False).check_hdf5_structure is False

    with pytest.raises(ValueError, match="max_coord_read_elements"):
        CfLintConfig(max_coord_read_elements=0)
    with pytest.raises(ValueError, match="lat_bounds_range"):
        AcddConfig(lat_bounds_range=(40.0, -40.0))
    with pytest.raises(ValueError, match="missing_severity"):
        AcddConfig(missing_severity="fatal")


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF4_CLASSIC"])
def test_validate_archival_passes_clean_datasets(tmp_path: Path, fmt: str) -> None:
    target = tmp_path / f"clean_{fmt.lower()}.nc"
    ncr.to_netcdf(_build_archival_dataset(), str(target), format=fmt)

    cfg = ArchivalValidationConfig(
        lint=CfLintConfig(
            strict=True,
            check_coord_monotonic=True,
            check_bounds_values=True,
            acdd=AcddConfig(required_attrs=("title", "summary", "keywords")),
        )
    )
    lint_rep = lint_cf_archival(target, config=cfg.lint)
    assert isinstance(lint_rep, ArchivalCfReport)
    assert lint_rep.error_count == 0, lint_rep.to_text()
    assert lint_rep.warning_count == 0, lint_rep.to_text()
    assert lint_rep.exit_code(strict=True) == 0
    assert lint_rep.acdd_summary["completeness_ratio"] == 1.0

    val_rep = validate_archival(target, config=cfg)
    assert isinstance(val_rep, ArchivalValidationReport)
    assert val_rep.valid is True
    assert val_rep.exit_code == 0
    parsed = _strict_json_loads(val_rep.to_json())
    assert parsed["valid"] is True
    assert parsed["structural"]["ok"] is True
    sarif = _strict_json_loads(val_rep.to_sarif())
    assert sarif["version"] == "2.1.0"
    assert "PASS" in val_rep.to_text()


def test_cflint_archival_catches_cf_and_acdd_violations(tmp_path: Path) -> None:
    bad_path = tmp_path / "malformed_cf_acdd.nc"
    ds = {
        "dims": {"time": 2, "lat": 2, "lon": 2, "nv": 2},
        "attrs": {
            "Conventions": "CF-1.6",
            "date_created": "not-an-iso-date",
            "time_coverage_start": "2025-05-01T00:00:00Z",
            "time_coverage_end": "2025-01-01T00:00:00Z",
            "geospatial_lat_min": 45.0,
            "geospatial_lat_max": 10.0,
            "geospatial_lon_min": -250.0,
            "geospatial_lon_max": 400.0,
        },
        "vars": {
            "time": (
                ("time",),
                np.array([0.0, 1.0], dtype=np.float64),
                {
                    "standard_name": "time",
                    "units": "months since 0000-01-01 00:00:00",
                    "axis": "T",
                },
            ),
            "lat": (
                ("lat",),
                np.array([-10.0, 10.0], dtype=np.float64),
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                    "axis": "X",  # conflicts with latitude metadata
                    "positive": "up",  # invalid on non-Z axis
                    "bounds": "lat_bnds",
                    "_FillValue": -999.0,  # prohibited on coordinate variable
                },
            ),
            "lat_bnds": (
                ("lat", "nv"),
                np.array([[0.0, 5.0], [5.0, 15.0]], dtype=np.float64),  # -10 outside [0, 5]
                {"units": "K"},  # conflicts with degrees_north
            ),
            "lon": (
                ("lon",),
                np.array([10.0, 20.0], dtype=np.float64),
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                    "axis": "X",  # duplicate X axis with lat for var 'tas'
                },
            ),
            "tas": (
                ("time", "lat", "lon"),
                np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int16),
                {
                    "scale_factor": np.int16(0),  # zero & integer scale_factor on int16 var
                    "add_offset": np.int16(10),  # integer add_offset on packed int16 var
                    "_FillValue": np.int16(5),  # falls inside valid_range [0, 10]
                    "valid_range": np.array([0, 10], dtype=np.int16),
                    "cell_measures": "area: missing_area",
                },
            ),
        },
    }
    ncr.to_netcdf(
        ds,
        str(bad_path),
        format="NETCDF3_CLASSIC",
        encoding={"lat": {"_FillValue": -999.0}, "tas": {"_FillValue": np.int16(5)}},
    )

    cfg = CfLintConfig(check_bounds_values=True)
    rep = lint_cf_archival(bad_path, config=cfg)
    rule_ids = {d.rule_id for d in rep.diagnostics}

    expected = {
        "CF-CONV-003",
        "CF-TIME-005",
        "CF-TIME-006",
        "CF-TIME-007",
        "CF-COORD-006",
        "CF-COORD-007",
        "CF-COORD-008",
        "CF-COORD-009",
        "CF-BNDS-004",
        "CF-BNDS-005",
        "CF-MEAS-002",
        "CF-PACK-002",
        "CF-FILL-003",
        "CF-STDNAME-004",
        "ACDD-META-001",
        "ACDD-TIME-001",
        "ACDD-GEO-001",
    }
    assert expected.issubset(rule_ids), f"missing rules: {sorted(expected - rule_ids)}"
    assert rep.exit_code(strict=True) == 1

    # Also verify _FillValue dtype mismatch (CF-FILL-001 / CF-PACK-003) and CF-STDNAME-003
    # on a synthetic CDF-1 file (since netcdf-rust's own writer blocks mismatched _FillValue dtypes).
    mismatch_path = tmp_path / "fill_dtype_mismatch.nc"
    buf = bytearray(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))
    buf.extend(struct.pack(">II", 0x0000_000A, 1))
    buf.extend(struct.pack(">I", 1) + b"x\x00\x00\x00")
    buf.extend(struct.pack(">I", 2))
    buf.extend(struct.pack(">II", 0x0000_000C, 1))
    buf.extend(struct.pack(">I", 11) + b"Conventions\x00")
    buf.extend(struct.pack(">II", 2, 7) + b"CF-1.12\x00")
    buf.extend(struct.pack(">II", 0x0000_000B, 1))
    buf.extend(struct.pack(">I", 3) + b"tas\x00")
    buf.extend(struct.pack(">II", 1, 0))
    buf.extend(struct.pack(">II", 0x0000_000C, 3))
    buf.extend(struct.pack(">I", 13) + b"standard_name\x00\x00\x00")
    buf.extend(struct.pack(">II", 2, 15) + b"air_temperature\x00")
    buf.extend(struct.pack(">I", 5) + b"units\x00\x00\x00")
    buf.extend(struct.pack(">II", 2, 1) + b"m\x00\x00\x00")
    buf.extend(struct.pack(">I", 10) + b"_FillValue\x00\x00")
    buf.extend(struct.pack(">IId", 6, 1, -999.0))
    buf.extend(struct.pack(">II", 5, 8))
    begin_pos = len(buf)
    buf.extend(struct.pack(">I", 0))
    struct.pack_into(">I", buf, begin_pos, len(buf))
    buf.extend(struct.pack(">2f", 280.0, 281.0))
    mismatch_path.write_bytes(bytes(buf))

    m_rep = lint_cf_archival(mismatch_path)
    m_ids = {d.rule_id for d in m_rep.diagnostics}
    assert {"CF-FILL-001", "CF-STDNAME-003"}.issubset(m_ids)


def test_cflint_cell_measures_dim_and_unit_checks(tmp_path: Path) -> None:
    p = tmp_path / "bad_cell_measures.nc"
    ds = {
        "dims": {"lat": 2, "lon": 2, "extra": 3},
        "attrs": {"Conventions": "CF-1.12", "title": "Cell measures", "summary": "s", "keywords": "k"},
        "vars": {
            "bad_area": (("extra",), np.array([1.0, 2.0, 3.0]), {"units": "K"}),
            "tas": (
                ("lat", "lon"),
                np.ones((2, 2), dtype=np.float32),
                {
                    "standard_name": "air_temperature",
                    "units": "K",
                    "cell_measures": "area: bad_area",
                },
            ),
        },
    }
    ncr.to_netcdf(ds, str(p), format="NETCDF3_CLASSIC")
    rep = lint_cf_archival(p)
    meas_diags = [d for d in rep.diagnostics if d.rule_id == "CF-MEAS-003"]
    assert len(meas_diags) == 2


def test_validate_archival_detects_truncated_hdf5_and_unsanitized_attr(tmp_path: Path) -> None:
    clean_nc4 = tmp_path / "nc4_clean.nc"
    ncr.to_netcdf(_build_archival_dataset(), str(clean_nc4), format="NETCDF4_CLASSIC")

    trunc_nc4 = tmp_path / "nc4_truncated.nc"
    raw = clean_nc4.read_bytes()
    trunc_nc4.write_bytes(raw[:-32])
    trunc_rep = validate_archival(trunc_nc4)
    assert trunc_rep.valid is False
    assert trunc_rep.exit_code == 1
    assert any(d.rule_id == "STRUCT-INTEGRITY-001" for d in trunc_rep.diagnostics)

    leaked = tmp_path / "nc4_leaked_attr.nc"
    ds = _build_archival_dataset()
    ds["attrs"]["history"] = "generated from /home/ci_runner/private/input.nc"
    ncr.to_netcdf(ds, str(leaked), format="NETCDF4_CLASSIC")
    leak_rep = validate_archival(leaked, config=ArchivalValidationConfig(lint=CfLintConfig(strict=True)))
    assert leak_rep.valid is False
    assert leak_rep.structural["sanitized"] is False
    assert any(d.rule_id == "STRUCT-SANITIZE-001" for d in leak_rep.diagnostics)


def test_cflint_accepts_float32_acdd_bounds_and_nc_string_fill_value(tmp_path: Path) -> None:
    target = tmp_path / "f32_acdd_ncstring.nc"
    ds = _build_archival_dataset()
    ds["attrs"]["geospatial_lat_min"] = np.float32(-30.0)
    ds["attrs"]["geospatial_lat_max"] = np.float32(30.0)
    ds["attrs"]["geospatial_lon_min"] = np.int32(0)
    ds["attrs"]["geospatial_lon_max"] = np.int32(180)
    ds["vars"]["station_id"] = (
        ("lat",),
        np.array(["S1", "S2"], dtype=object),
        {"long_name": "Station Identifier"},
    )
    ncr.to_netcdf(
        ds,
        str(target),
        format="NETCDF4",
        encoding={"station_id": {"_FillValue": "NA"}},
    )
    rep = lint_cf_archival(
        target,
        config=CfLintConfig(
            strict=True,
            acdd=AcddConfig(required_attrs=("title", "summary", "keywords")),
        ),
    )
    rule_ids = {d.rule_id for d in rep.diagnostics}
    assert "ACDD-GEO-001" not in rule_ids, rep.to_text()
    assert "CF-PACK-003" not in rule_ids, rep.to_text()
    assert rep.error_count == 0, rep.to_text()


def test_verify_h5py_dimension_scales_handles_null_reference_gracefully() -> None:
    from netcdfrust import cflint as cflint_mod

    class _FakeDataset:
        def __init__(self, attrs: dict, ndim: int = 1) -> None:
            self.attrs = attrs
            self.ndim = ndim
            self.id = object()

    class _FakeH5ds:
        @staticmethod
        def is_scale(_id: object) -> bool:
            return False

        @staticmethod
        def is_attached(_a: object, _b: object, _ax: int) -> bool:
            return True

    class _FakeH5py:
        Dataset = _FakeDataset
        h5ds = _FakeH5ds

    class _FakeFile:
        def visititems(self, cb) -> None:
            cb("tas", _FakeDataset({"DIMENSION_LIST": [[None]]}, ndim=1))

        def __getitem__(self, _ref: object) -> object:
            raise ValueError("must not dereference null ref")

    orig = cflint_mod.importlib.import_module
    try:
        cflint_mod.importlib.import_module = lambda name: _FakeH5py if name == "h5py" else orig(name)  # type: ignore[method-assign]
        diags: list[cflint_mod.LintDiagnostic] = []
        ok = cflint_mod._verify_h5py_dimension_scales(_FakeFile(), "fake.nc", diags)
    finally:
        cflint_mod.importlib.import_module = orig  # type: ignore[method-assign]
    assert ok is False
    assert any(d.rule_id == "STRUCT-HDF5-002" and "null" in d.message for d in diags)
