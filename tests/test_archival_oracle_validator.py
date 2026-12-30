"""Tests for the archival external-oracle validator script and HDF5 hygiene parser."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys

import numpy as np

import netcdfrust as ncr

_VALIDATOR_PATH = Path(__file__).resolve().parents[1] / "tools" / "validate_archival_oracle.py"


def _load_validator_module():
    spec = importlib.util.spec_from_file_location("validate_archival_oracle", _VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_tool_output_and_fail_on_warning_behavior() -> None:
    mod = _load_validator_module()
    cfg_strict = mod.OracleValidatorConfig(fail_on_warning=True)
    cfg_lenient = mod.OracleValidatorConfig(fail_on_warning=False)

    warn_out = mod.evaluate_tool_result(
        "h5stat",
        "sample.nc",
        0,
        "File space information: 0 errors",
        "Warning: object header has non-standard padding",
        cfg_strict,
    )
    assert warn_out.status == "failed"
    assert len(warn_out.warnings) == 1

    lenient_out = mod.evaluate_tool_result(
        "h5stat",
        "sample.nc",
        0,
        "File space information: 0 errors",
        "Warning: object header has non-standard padding",
        cfg_lenient,
    )
    assert lenient_out.status == "passed"

    hdf_diag = mod.evaluate_tool_result(
        "h5dump",
        "sample.nc",
        0,
        "",
        "HDF5-DIAG: Error detected in HDF5 (1.14.0) thread 0:",
        cfg_lenient,
    )
    assert hdf_diag.status == "failed"
    assert len(hdf_diag.errors) == 1

    clean_out = mod.evaluate_tool_result(
        "ncdump",
        "sample.nc",
        0,
        "netcdf sample {\n  // 0 warnings, 0 errors\n}",
        "",
        cfg_strict,
    )
    assert clean_out.status == "passed"
    assert clean_out.warnings == ()
    assert clean_out.errors == ()


def test_sanitize_text_scrubs_local_paths() -> None:
    mod = _load_validator_module()
    sample = "Failed opening /home/runner/work/data.nc and /data" + "4/scratch/out.nc"
    scrubbed = mod.sanitize_text(sample)
    assert "/home/" not in scrubbed
    assert ("/data" + "4/") not in scrubbed
    assert "<path>/" in scrubbed


def test_inspect_hdf5_structure_detects_eof_and_checksum_corruption(tmp_path: Path) -> None:
    mod = _load_validator_module()
    cfg = mod.OracleValidatorConfig(enabled_tools=())

    ds = {
        "dims": {"x": 4},
        "attrs": {"Conventions": "CF-1.12", "title": "Oracle check"},
        "vars": {"x": (("x",), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), {"units": "m"})},
    }
    clean_nc4 = tmp_path / "clean_nc4_classic.nc"
    ncr.to_netcdf(ds, str(clean_nc4), format="NETCDF4_CLASSIC")

    clean_audit = mod.inspect_hdf5_structure(clean_nc4, cfg)
    assert clean_audit.ok is True
    assert clean_audit.kind == "hdf5"
    assert clean_audit.eof_matches_size is True
    assert clean_audit.superblock_version in (0, 1, 2, 3)

    # Corrupt EOF / truncate file
    trunc_nc4 = tmp_path / "trunc_nc4.nc"
    raw = bytearray(clean_nc4.read_bytes())
    trunc_nc4.write_bytes(bytes(raw[:-8]))
    trunc_audit = mod.inspect_hdf5_structure(trunc_nc4, cfg)
    assert trunc_audit.ok is False
    assert trunc_audit.eof_matches_size is False

    # Corrupt superblock checksum when superblock v2/v3 is present
    if clean_audit.superblock_version in (2, 3):
        corrupt_sb = tmp_path / "corrupt_sb.nc"
        bad_raw = bytearray(raw)
        off_sz = bad_raw[9]
        sb_ck_pos = 12 + off_sz * 4
        bad_val = struct.unpack_from("<I", bad_raw, sb_ck_pos)[0] ^ 0xDEAD_BEEF
        struct.pack_into("<I", bad_raw, sb_ck_pos, bad_val)
        corrupt_sb.write_bytes(bytes(bad_raw))
        sb_audit = mod.inspect_hdf5_structure(corrupt_sb, cfg)
        assert sb_audit.ok is False
        assert any("superblock" in e and "checksum mismatch" in e for e in sb_audit.errors)


def test_validator_cli_json_output_is_clean_and_sanitized(tmp_path: Path, capsys) -> None:
    mod = _load_validator_module()
    ds = {
        "dims": {"x": 3},
        "attrs": {"Conventions": "CF-1.12", "title": "CLI validator test"},
        "vars": {"x": (("x",), np.array([1.0, 2.0, 3.0], dtype=np.float64), {"units": "m"})},
    }
    for fmt, name in (("NETCDF3_CLASSIC", "c1.nc"), ("NETCDF4_CLASSIC", "nc4c.nc")):
        ncr.to_netcdf(ds, str(tmp_path / name), format=fmt)

    rc = mod.main([str(tmp_path), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["files_checked"] == 2
    assert len(payload["structural"]) == 2
    for item in payload["structural"]:
        assert item["ok"] is True


def test_validator_handles_null_hdf5_reference_without_crashing() -> None:
    mod = _load_validator_module()
    cfg = mod.OracleValidatorConfig(enabled_tools=())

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

    orig = mod.importlib.import_module
    try:
        mod.importlib.import_module = lambda name: _FakeH5py if name == "h5py" else orig(name)  # type: ignore[method-assign]
        errs: list[str] = []
        ok = mod._check_h5py_nc4_hygiene(_FakeFile(), cfg, errs)
    finally:
        mod.importlib.import_module = orig  # type: ignore[method-assign]
    assert ok is False
    assert any("null HDF5 object reference" in e for e in errs)


def test_inspect_hdf5_structure_records_h5py_open_error_without_crashing(tmp_path: Path) -> None:
    mod = _load_validator_module()
    cfg = mod.OracleValidatorConfig(enabled_tools=())

    ds = {
        "dims": {"x": 4},
        "attrs": {"Conventions": "CF-1.12", "title": "Oracle open error test"},
        "vars": {"x": (("x",), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), {"units": "m"})},
    }
    clean_nc4 = tmp_path / "clean_nc4_classic.nc"
    ncr.to_netcdf(ds, str(clean_nc4), format="NETCDF4_CLASSIC")
    trunc_nc4 = tmp_path / "trunc_nc4.nc"
    trunc_nc4.write_bytes(clean_nc4.read_bytes()[:-8])

    class _BrokenH5py:
        @staticmethod
        def File(_path: object, _mode: str = "r") -> object:
            raise OSError("Unable to synchronously open file /home/runner/work/bad.nc")

    orig_find_spec = mod.importlib.util.find_spec
    orig_import_module = mod.importlib.import_module
    try:
        mod.importlib.util.find_spec = (  # type: ignore[method-assign]
            lambda name, *args, **kwargs: (
                object() if name == "h5py" else orig_find_spec(name, *args, **kwargs)
            )
        )
        mod.importlib.import_module = (  # type: ignore[method-assign]
            lambda name, *args, **kwargs: (
                _BrokenH5py if name == "h5py" else orig_import_module(name, *args, **kwargs)
            )
        )
        for target in (trunc_nc4, clean_nc4):
            audit = mod.inspect_hdf5_structure(target, cfg)
            assert audit.ok is False
            assert audit.scales_checked is False
            assert audit.scales_ok is None
            assert any("h5py failed to open HDF5 file" in e for e in audit.errors)
            assert all("/home/" not in e for e in audit.errors)
    finally:
        mod.importlib.util.find_spec = orig_find_spec  # type: ignore[method-assign]
        mod.importlib.import_module = orig_import_module  # type: ignore[method-assign]
