"""Tests for pure-Rust compare_netcdf / diff and lint_cf / cf-check APIs and CLI."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from netcdfrust import CfLintReport, DiffReport, compare_netcdf, lint_cf
from netcdfrust.cli import main as cli_main


def _strict_json_loads(raw: str) -> dict:
    def _reject(token: str) -> None:
        raise AssertionError(f"non-RFC-8259 JSON constant: {token!r}")

    return json.loads(raw, parse_constant=_reject)


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _push_name(buf: bytearray, name: str) -> None:
    raw = name.encode("utf-8")
    buf.extend(struct.pack(">I", len(raw)))
    buf.extend(raw)
    _pad4(buf)


def _write_attrs(buf: bytearray, attrs: list[tuple[str, str, object]]) -> None:
    if not attrs:
        buf.extend(struct.pack(">II", 0, 0))
        return
    buf.extend(struct.pack(">II", 0x0000_000C, len(attrs)))
    for name, kind, value in attrs:
        _push_name(buf, name)
        if kind == "char":
            assert isinstance(value, str)
            raw = value.encode("utf-8")
            buf.extend(struct.pack(">II", 2, len(raw)))
            buf.extend(raw)
            _pad4(buf)
        elif kind == "f64":
            assert isinstance(value, float)
            buf.extend(struct.pack(">IId", 6, 1, value))
        elif kind == "f32":
            assert isinstance(value, float)
            buf.extend(struct.pack(">IIf", 5, 1, value))
        else:
            raise AssertionError(f"unsupported attr kind: {kind}")


def _write_cdf1(
    path: Path,
    dims: list[tuple[str, int]],
    global_attrs: list[tuple[str, str, object]],
    vars_spec: list[tuple[str, list[int], int, list[tuple[str, str, object]], bytes]],
) -> Path:
    buf = bytearray(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))
    if not dims:
        buf.extend(struct.pack(">II", 0, 0))
    else:
        buf.extend(struct.pack(">II", 0x0000_000A, len(dims)))
        for name, size in dims:
            _push_name(buf, name)
            buf.extend(struct.pack(">I", size))
    _write_attrs(buf, global_attrs)

    begin_positions: list[int] = []
    vsizes: list[int] = []
    buf.extend(struct.pack(">II", 0x0000_000B, len(vars_spec)))
    for name, dim_ids, nc_type, attrs, payload in vars_spec:
        _push_name(buf, name)
        buf.extend(struct.pack(">I", len(dim_ids)))
        for dim_id in dim_ids:
            buf.extend(struct.pack(">I", dim_id))
        _write_attrs(buf, attrs)
        padded = (len(payload) + 3) & ~3
        buf.extend(struct.pack(">II", nc_type, padded))
        vsizes.append(padded)
        begin_positions.append(len(buf))
        buf.extend(struct.pack(">I", 0))

    for idx, (_name, _dims, _t, _a, payload) in enumerate(vars_spec):
        offset = len(buf)
        buf.extend(payload)
        buf.extend(b"\x00" * (vsizes[idx] - len(payload)))
        struct.pack_into(">I", buf, begin_positions[idx], offset)

    path.write_bytes(bytes(buf))
    return path


def test_compare_api_and_cli_classic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    left = _write_cdf1(
        tmp_path / "left.nc",
        [("x", 4)],
        [("history", "char", "run1")],
        [("tas", [0], 6, [("units", "char", "K")], struct.pack(">4d", 280.0, 281.0, 282.0, 283.0))],
    )
    right = _write_cdf1(
        tmp_path / "right.nc",
        [("x", 4)],
        [("history", "char", "run2")],
        [("tas", [0], 6, [("units", "char", "K")], struct.pack(">4d", 280.0, 281.001, 282.0, 283.0))],
    )

    rep = compare_netcdf(str(left), str(right), ignore_attrs=["history"], atol=1e-2)
    assert isinstance(rep, DiffReport)
    assert rep.identical is True
    assert rep.exit_code == 0
    assert _strict_json_loads(rep.to_json())["identical"] is True

    rc_diff = cli_main(["diff", str(left), str(right), "--ignore-attr", "history", "--json"])
    assert rc_diff == 1
    payload = _strict_json_loads(capsys.readouterr().out)
    assert payload["identical"] is False
    assert payload["variable_diffs"][0]["n_differing"] == 1
    assert payload["variable_diffs"][0]["worst_index"] == [1]

    rc_cmp = cli_main(
        ["compare", str(left), str(right), "--ignore-attr", "history", "-t", "1e-2", "-q"]
    )
    assert rc_cmp == 0
    assert "IDENTICAL" in capsys.readouterr().out

    rc_err = cli_main(["diff", str(tmp_path / "missing.nc"), str(right)])
    assert rc_err == 2


def test_cf_lint_api_and_cli_sarif(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean = _write_cdf1(
        tmp_path / "clean.nc",
        [("lat", 2)],
        [
            ("Conventions", "char", "CF-1.12"),
            ("title", "char", "Clean"),
            ("institution", "char", "Test"),
            ("source", "char", "Test"),
            ("history", "char", "Test"),
            ("references", "char", "Test"),
            ("comment", "char", "Test"),
        ],
        [
            (
                "lat",
                [0],
                6,
                [("standard_name", "char", "latitude"), ("units", "char", "degrees_north")],
                struct.pack(">2d", -10.0, 10.0),
            )
        ],
    )
    rep = lint_cf(str(clean))
    assert isinstance(rep, CfLintReport)
    assert rep.error_count == 0
    assert rep.warning_count == 0
    assert rep.exit_code(strict=True) == 0

    broken = _write_cdf1(
        tmp_path / "broken.nc",
        [("lat", 3)],
        [("Conventions", "char", "CF-1.12")],
        [
            (
                "lat",
                [0],
                6,
                [
                    ("standard_name", "char", "latitude"),
                    ("units", "char", "degrees_north"),
                    ("bounds", "char", "missing_bnds"),
                ],
                struct.pack(">3d", 0.0, 2.0, 1.0),
            ),
            (
                "tas",
                [0],
                5,
                [
                    ("standard_name", "char", "air_temperature"),
                    ("units", "char", "m"),
                    ("_FillValue", "f64", -999.0),
                ],
                struct.pack(">3f", 280.0, 281.0, 282.0),
            ),
        ],
    )
    rc = cli_main(
        ["cf-check", str(broken), "--format", "sarif", "--check-coord-monotonic"]
    )
    assert rc == 1
    sarif = _strict_json_loads(capsys.readouterr().out)
    assert sarif["version"] == "2.1.0"
    rule_ids = {r["ruleId"] for r in sarif["runs"][0]["results"]}
    assert {"CF-BNDS-001", "CF-COORD-003", "CF-STDNAME-003", "CF-FILL-001"}.issubset(rule_ids)

    rc_json = cli_main(["cf-check", str(broken), "--format", "json"])
    assert rc_json == 1
    parsed = _strict_json_loads(capsys.readouterr().out)
    assert parsed["error_count"] >= 3

    rc_missing = cli_main(["cf-check", str(tmp_path / "does_not_exist.nc")])
    assert rc_missing == 2


def test_netcdf4_groups_rechunking_and_udt_compare(tmp_path: Path) -> None:
    nc4 = pytest.importorskip("netCDF4")
    np = pytest.importorskip("numpy")

    p1 = tmp_path / "nc4_a.nc"
    p2 = tmp_path / "nc4_b.nc"
    arr = np.arange(64, dtype=np.float32).reshape(8, 8)
    for path, chunks, history in [(p1, (4, 4), "a"), (p2, (2, 8), "b")]:
        with nc4.Dataset(path, "w") as ds:
            ds.history = history
            ds.createDimension("y", 8)
            ds.createDimension("x", 8)
            v = ds.createVariable("temp", "f4", ("y", "x"), chunksizes=chunks)
            v[:] = arr
            grp = ds.createGroup("meta")
            s = grp.createVariable("tag", str, ("y",))
            s[:] = np.array([f"r{i}" for i in range(8)], dtype=object)

            enum_t = ds.createEnumType(np.uint8, "flag_t", {"OK": 0, "BAD": 1})
            ev = ds.createVariable("status", enum_t, ("y",))
            ev[:] = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=np.uint8)

    same = compare_netcdf(
        str(p1),
        str(p2),
        ignore_attrs=["history"],
        slab_budget_bytes=128,
        compare_chunking=False,
    )
    assert same.identical is True

    chunk_diff = compare_netcdf(
        str(p1),
        str(p2),
        ignore_attrs=["history"],
        compare_chunking=True,
    )
    assert chunk_diff.identical is False
    assert any(d["kind"] == "variable_chunk_shape_mismatch" for d in chunk_diff.schema_diffs)

    # Exact > 2^53 int64 diff detection.
    pi1 = tmp_path / "i64_a.nc"
    pi2 = tmp_path / "i64_b.nc"
    big = (1 << 55) + 1
    for path, val in [(pi1, big), (pi2, big + 1)]:
        with nc4.Dataset(path, "w") as ds:
            ds.createDimension("x", 1)
            v = ds.createVariable("id", "i8", ("x",))
            v[0] = val
    i_rep = compare_netcdf(str(pi1), str(pi2))
    assert i_rep.identical is False
    assert i_rep.variable_diffs[0]["exact_int_max_abs"] == "1"
