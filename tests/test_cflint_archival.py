"""Tests for CF-1.8–1.13 / ACDD-1.3 archival linting and combined structural validation."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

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
                np.array(
                    [[[280.0, 281.0], [282.0, 283.0]], [[284.0, 285.0], [286.0, 287.0]]], dtype=np.float32
                ),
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


def test_cli_validate_archival_formats_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from netcdfrust.cli import main as cli_main

    clean_path = tmp_path / "cli_clean_archival.nc"
    ncr.to_netcdf(_build_archival_dataset(), str(clean_path), format="NETCDF4_CLASSIC")

    # Clean dataset passes in text, json, sarif, and atomic -o output modes.
    rc = cli_main(
        [
            "validate",
            str(clean_path),
            "--archival",
            "--strict",
            "--check-coord-monotonic",
            "--check-bounds-values",
            "--acdd-required",
            "title,summary,keywords",
        ]
    )
    assert rc == 0
    assert "PASS" in capsys.readouterr().out

    rc = cli_main(["validate", str(clean_path), "--archival", "--format", "json"])
    assert rc == 0
    payload = _strict_json_loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["exit_code"] == 0
    assert payload["structural"]["ok"] is True
    assert payload["acdd"]["completeness_ratio"] == 1.0

    sarif_out = tmp_path / "archival.sarif"
    rc = cli_main(["validate", str(clean_path), "--archival", "--format", "sarif", "-o", str(sarif_out)])
    assert rc == 0
    sarif = _strict_json_loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "netcdf-rust-validate-archival"

    # Existing non-archival validate remains unchanged (emits {"path", "ok", "integrity", "cf"}).
    rc = cli_main(["validate", str(clean_path), "--json"])
    assert rc == 0
    legacy = _strict_json_loads(capsys.readouterr().out)
    assert set(legacy.keys()) == {"path", "ok", "integrity", "cf"}
    assert legacy["ok"] is True

    # Missing required ACDD attribute fails in --archival mode and passes when --no-acdd is set.
    missing_acdd = tmp_path / "cli_missing_acdd.nc"
    ds_no_title = _build_archival_dataset()
    ds_no_title["attrs"] = {k: v for k, v in ds_no_title["attrs"].items() if k != "title"}
    ncr.to_netcdf(ds_no_title, str(missing_acdd), format="NETCDF3_CLASSIC")

    rc = cli_main(["validate", str(missing_acdd), "--archival", "--acdd-required", "title", "--json"])
    assert rc == 1
    fail_payload = _strict_json_loads(capsys.readouterr().out)
    assert fail_payload["valid"] is False
    assert any(d["rule_id"] == "ACDD-META-001" for d in fail_payload["diagnostics"])

    rc = cli_main(["validate", str(missing_acdd), "--archival", "--no-acdd", "--strict", "--json"])
    assert rc == 0
    no_acdd_payload = _strict_json_loads(capsys.readouterr().out)
    assert no_acdd_payload["valid"] is True
    assert no_acdd_payload["acdd"]["enabled"] is False

    # Unsanitized host path fails under --strict and is skipped with --no-sanitized-metadata.
    leaked = tmp_path / "cli_leaked_attr.nc"
    ds_leaked = _build_archival_dataset()
    ds_leaked["attrs"]["history"] = "built from /home/ci_runner/private/source.nc"
    ncr.to_netcdf(ds_leaked, str(leaked), format="NETCDF4_CLASSIC")

    rc = cli_main(["validate", str(leaked), "--archival", "--strict", "--json"])
    assert rc == 1
    leaked_payload = _strict_json_loads(capsys.readouterr().out)
    assert leaked_payload["structural"]["sanitized"] is False

    rc = cli_main(["validate", str(leaked), "--archival", "--strict", "--no-sanitized-metadata", "--json"])
    assert rc == 0
    _ = capsys.readouterr()


def test_cli_validate_archival_is_lazily_imported() -> None:
    code = (
        "import sys\n"
        "import netcdfrust.cli as cli\n"
        "parser = cli._build_parser()\n"
        "args = parser.parse_args(['validate', 'sample.nc', '--archival'])\n"
        "assert args.archival is True\n"
        "bad = [m for m in ('netcdfrust.cflint', 'numpy', 'xarray') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    help_res = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "validate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "--archival" in help_res.stdout
    std_line = next(
        (line for line in help_res.stdout.splitlines() if "--standard-name-table" in line),
        "",
    )
    assert "(archival mode)" not in std_line


@pytest.mark.parametrize(
    ("extra_args", "expected_flags"),
    [
        (["--check-bounds-values"], ["--check-bounds-values"]),
        (["--no-acdd"], ["--no-acdd"]),
        (["--acdd-required", "title"], ["--acdd-required"]),
        (["--no-hdf5-structure"], ["--no-hdf5-structure"]),
        (["--no-sanitized-metadata"], ["--no-sanitized-metadata"]),
        (
            ["--check-bounds-values", "--acdd-required", "title"],
            ["--check-bounds-values", "--acdd-required"],
        ),
    ],
)
def test_cli_validate_rejects_archival_only_flags_without_archival(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_flags: list[str],
) -> None:
    from netcdfrust.cli import main as cli_main

    sample = tmp_path / "clean.nc"
    ncr.to_netcdf(_build_archival_dataset(), str(sample), format="NETCDF3_CLASSIC")

    rc = cli_main(["validate", str(sample), *extra_args])
    assert rc != 0
    captured = capsys.readouterr()
    assert "--archival" in captured.err
    for flag in expected_flags:
        assert flag in captured.err

    for json_flag in (["--json"], ["--format", "json"]):
        rc_json = cli_main(["validate", str(sample), *extra_args, *json_flag])
        assert rc_json != 0
        captured_json = capsys.readouterr()
        err_payload = _strict_json_loads(captured_json.err)
        assert err_payload["error"]["type"] == "ValueError"
        assert "--archival" in err_payload["error"]["message"]
        for flag in expected_flags:
            assert flag in err_payload["error"]["message"]


def test_cli_validate_non_archival_forwards_standard_name_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from netcdfrust.cli import main as cli_main

    nc_path = tmp_path / "custom_stdname.nc"
    ds = _build_archival_dataset()
    dims, data, attrs = ds["vars"]["tas"]
    custom_attrs = dict(attrs)
    custom_attrs["standard_name"] = "custom_surface_flux_demo"
    ds["vars"]["tas"] = (dims, data, custom_attrs)
    ncr.to_netcdf(ds, str(nc_path), format="NETCDF3_CLASSIC")

    matching_xml = tmp_path / "matching_table.xml"
    matching_xml.write_text(
        "<standard_name_table>\n"
        '  <entry id="time"><canonical_units>s</canonical_units></entry>\n'
        '  <entry id="latitude"><canonical_units>degree_north</canonical_units></entry>\n'
        '  <entry id="longitude"><canonical_units>degree_east</canonical_units></entry>\n'
        '  <entry id="custom_surface_flux_demo"><canonical_units>K</canonical_units></entry>\n'
        "</standard_name_table>\n",
        encoding="utf-8",
    )

    rc_ok = cli_main(
        [
            "validate",
            str(nc_path),
            "--standard-name-table",
            str(matching_xml),
            "--json",
        ]
    )
    assert rc_ok == 0
    ok_payload = _strict_json_loads(capsys.readouterr().out)
    assert set(ok_payload.keys()) == {"path", "ok", "integrity", "cf"}
    assert ok_payload["ok"] is True
    assert not any(
        d["rule_id"] in {"CF-STDNAME-002", "CF-STDNAME-003"} for d in ok_payload["cf"]["diagnostics"]
    )

    mismatch_xml = tmp_path / "mismatch_table.xml"
    mismatch_xml.write_text(
        "<standard_name_table>\n"
        '  <entry id="time"><canonical_units>s</canonical_units></entry>\n'
        '  <entry id="latitude"><canonical_units>degree_north</canonical_units></entry>\n'
        '  <entry id="longitude"><canonical_units>degree_east</canonical_units></entry>\n'
        '  <entry id="custom_surface_flux_demo"><canonical_units>m</canonical_units></entry>\n'
        "</standard_name_table>\n",
        encoding="utf-8",
    )

    rc_bad = cli_main(
        [
            "validate",
            str(nc_path),
            "--standard-name-table",
            str(mismatch_xml),
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_payload = _strict_json_loads(capsys.readouterr().out)
    assert bad_payload["ok"] is False
    assert any(d["rule_id"] == "CF-STDNAME-003" for d in bad_payload["cf"]["diagnostics"])


def test_cli_validate_non_archival_sarif_merges_integrity_failures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import netcdfrust._netcdfrust_rs as rs_mod
    from netcdfrust.cli import main as cli_main

    clean_nc4 = tmp_path / "clean_non_archival.nc"
    ncr.to_netcdf(_build_archival_dataset(), str(clean_nc4), format="NETCDF4_CLASSIC")

    trunc_nc4 = tmp_path / "trunc_non_archival.nc"
    trunc_nc4.write_bytes(clean_nc4.read_bytes()[:-32])

    rc_trunc = cli_main(["validate", str(trunc_nc4), "--format", "sarif"])
    assert rc_trunc == 1
    sarif_trunc = _strict_json_loads(capsys.readouterr().out)
    assert sarif_trunc["version"] == "2.1.0"
    run_trunc = sarif_trunc["runs"][0]
    trunc_results = [r for r in run_trunc["results"] if r["ruleId"] == "STRUCT-INTEGRITY-001"]
    assert len(trunc_results) >= 1
    assert all(r["level"] == "error" for r in trunc_results)
    trunc_rules = {r["id"]: r for r in run_trunc["tool"]["driver"]["rules"]}
    assert "STRUCT-INTEGRITY-001" in trunc_rules
    assert trunc_rules["STRUCT-INTEGRITY-001"]["defaultConfiguration"]["level"] == "error"

    # Unreadable/invalid-magic file where lint_cf cannot open the file still emits valid SARIF.
    bad_magic = tmp_path / "corrupt_magic.nc"
    bad_magic.write_bytes(b"NOT_A_VALID_NETCDF_FILE_HEADER")

    rc_bad = cli_main(["validate", str(bad_magic), "--format", "sarif"])
    assert rc_bad == 1
    sarif_bad = _strict_json_loads(capsys.readouterr().out)
    assert sarif_bad["version"] == "2.1.0"
    run_bad = sarif_bad["runs"][0]
    bad_results = [r for r in run_bad["results"] if r["ruleId"] == "STRUCT-INTEGRITY-001"]
    assert len(bad_results) >= 1
    assert all(r["level"] == "error" for r in bad_results)
    bad_rules = {r["id"]: r for r in run_bad["tool"]["driver"]["rules"]}
    assert "STRUCT-INTEGRITY-001" in bad_rules

    # Fallback STRUCT-INTEGRITY-001 result is emitted even when scan_rep contains no events.
    monkeypatch.setattr(
        rs_mod,
        "scan_file",
        lambda *_a, **_kw: {"exit_code": 1, "json": json.dumps({"events": []}), "text": ""},
    )
    rc_fallback = cli_main(["validate", str(clean_nc4), "--format", "sarif"])
    assert rc_fallback == 1
    fallback_sarif = _strict_json_loads(capsys.readouterr().out)
    assert fallback_sarif["version"] == "2.1.0"
    fb_run = fallback_sarif["runs"][0]
    fb_results = [r for r in fb_run["results"] if r["ruleId"] == "STRUCT-INTEGRITY-001"]
    assert len(fb_results) == 1
    assert fb_results[0]["level"] == "error"
    assert any(r["id"] == "STRUCT-INTEGRITY-001" for r in fb_run["tool"]["driver"]["rules"])

    # Also verify non-archival validate preserves lazy imports (no cflint/numpy/xarray loaded).
    lazy_code = (
        "import sys\n"
        "from netcdfrust.cli import main\n"
        f"rc = main(['validate', {str(clean_nc4)!r}, '--format', 'sarif'])\n"
        "assert rc == 0, rc\n"
        "bad = [m for m in ('netcdfrust.cflint', 'numpy', 'xarray') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    lazy_res = subprocess.run(
        [sys.executable, "-B", "-c", lazy_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lazy_res.returncode == 0, lazy_res.stderr
