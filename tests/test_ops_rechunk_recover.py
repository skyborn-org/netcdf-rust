"""End-to-end Python and netCDF4 oracle parity tests for file ops, rechunk, recovery, and telemetry."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest

import netcdfrust
from netcdfrust import (
    concat_netcdf,
    convert_netcdf_kind,
    get_log_level,
    plan_two_stage_rechunk,
    profile_netcdf_read,
    rechunk_netcdf,
    recover_file,
    scan_file,
    set_log_level,
    subset_netcdf,
    trace_io,
    transpose_netcdf,
)
from netcdfrust.cli import main as cli_main

netCDF4 = pytest.importorskip("netCDF4")


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _write_monthly_oracle(
    path: pathlib.Path,
    month: int,
    nt: int = 2,
    ny: int = 16,
    nx: int = 16,
    time_chunk: int | None = 1,
) -> np.ndarray:
    rng = np.random.default_rng(100 + month)
    data = rng.standard_normal((nt, ny, nx), dtype=np.float32)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        vt = (
            ds.createVariable("time", "f8", ("time",), chunksizes=(time_chunk,))
            if time_chunk is not None
            else ds.createVariable("time", "f8", ("time",))
        )
        vl = ds.createVariable("lat", "f8", ("lat",))
        vo = ds.createVariable("lon", "f8", ("lon",))
        v = ds.createVariable(
            "tas",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=4,
            shuffle=True,
            fletcher32=True,
            chunksizes=(1, ny, nx),
            fill_value=np.float32(-9999.0),
        )
        vt[:] = np.arange(month * nt, (month + 1) * nt, dtype=np.float64)
        vl[:] = np.linspace(-80.0, 80.0, ny)
        vo[:] = np.linspace(0.0, 355.0, nx)
        v[:] = data
    return data


def test_concat_subset_convert_netcdf4_bit_exact(tmp_path: pathlib.Path) -> None:
    files: list[str] = []
    expected_parts: list[np.ndarray] = []
    for m in range(6):
        p = tmp_path / f"mon_{m:02d}.nc"
        expected_parts.append(_write_monthly_oracle(p, m))
        files.append(str(p))
    expected = np.concatenate(expected_parts, axis=0)

    cat_out = tmp_path / "cat.nc"
    cat_rep = concat_netcdf(files, str(cat_out), dim="time", mode="record")
    assert cat_rep["raw_chunks_copied"] == 24
    assert cat_rep["chunks_recoded"] == 0
    tas_entry = next(e for e in cat_rep["entries"] if e["variable"] == "tas")
    assert tas_entry["mode"] == "raw_passthrough"
    with netCDF4.Dataset(cat_out, "r") as ds:
        got = np.asarray(ds["tas"][:], dtype=np.float32)
    assert float(np.max(np.abs(got - expected))) == 0.0
    assert _sha256_array(got) == _sha256_array(expected)

    # Also verify unaligned default netCDF4 time chunking falls back cleanly for `time`
    # while still passing `tas` through raw without decompression.
    mixed_files = []
    for m in range(3):
        mp = tmp_path / f"mix_{m:02d}.nc"
        _write_monthly_oracle(mp, m, time_chunk=None)
        mixed_files.append(str(mp))
    mixed_out = tmp_path / "cat_mixed.nc"
    mixed_rep = concat_netcdf(mixed_files, str(mixed_out), dim="time", mode="record")
    assert mixed_rep["raw_chunks_copied"] == 6
    assert mixed_rep["chunks_recoded"] == 3
    with netCDF4.Dataset(mixed_out, "r") as ds:
        got_mix = np.asarray(ds["tas"][:], dtype=np.float32)
    assert _sha256_array(got_mix) == _sha256_array(np.concatenate(expected_parts[:3], axis=0))

    sub_out = tmp_path / "sub.nc"
    sub_rep = subset_netcdf(
        str(cat_out),
        str(sub_out),
        variables=["tas"],
        hyperslab={"time": (2, 10, 2), "lat": (1, 15, 3)},
        fix_all_unlimited=True,
    )
    assert sub_rep["output_path"] == str(sub_out)
    exp_sub = expected[2:10:2, 1:15:3, :]
    with netCDF4.Dataset(sub_out, "r") as ds:
        assert not ds.dimensions["time"].isunlimited()
        got_sub = np.asarray(ds["tas"][:], dtype=np.float32)
    assert float(np.max(np.abs(got_sub - exp_sub))) == 0.0
    assert _sha256_array(got_sub) == _sha256_array(exp_sub)

    cls_out = tmp_path / "classic.nc"
    convert_netcdf_kind(str(sub_out), str(cls_out), "classic", fix_all_unlimited=True)
    with netCDF4.Dataset(cls_out, "r") as ds:
        assert ds.data_model == "NETCDF3_CLASSIC"
        got_cls = np.asarray(ds["tas"][:], dtype=np.float32)
    assert _sha256_array(got_cls) == _sha256_array(exp_sub)


def test_rechunk_and_transpose_netcdf4_bit_exact(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src.nc"
    dst = tmp_path / "rechunked.nc"
    dst_t = tmp_path / "transposed.nc"
    spill = tmp_path / "spill"
    spill.mkdir()
    shape = (32, 32, 32)
    data = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    with netCDF4.Dataset(src, "w", format="NETCDF4") as ds:
        ds.createDimension("time", shape[0])
        ds.createDimension("lat", shape[1])
        ds.createDimension("lon", shape[2])
        v = ds.createVariable("tas", "f4", ("time", "lat", "lon"), chunksizes=(1, 32, 32), zlib=True)
        v[:] = data

    plan = plan_two_stage_rechunk(list(shape), [1, 32, 32], [32, 8, 8], 4, 32 * 1024)
    assert plan["stage_count"] == 2
    assert plan["estimated_peak_bytes"] <= 32 * 1024

    rep = rechunk_netcdf(
        str(src),
        str(dst),
        variable_chunks={"tas": [32, 8, 8]},
        max_mem_bytes=32 * 1024,
        temp_dir=str(spill),
        deflate_level=3,
        shuffle=True,
    )
    assert rep["max_stage_count"] == 2
    assert list(spill.iterdir()) == []
    with netCDF4.Dataset(dst, "r") as ds:
        got = np.asarray(ds["tas"][:], dtype=np.float32)
    assert _sha256_array(got) == _sha256_array(data)

    transpose_netcdf(
        str(src),
        str(dst_t),
        {"tas": [1, 2, 0]},
        variable_chunks={"tas": [8, 8, 32]},
        max_mem_bytes=32 * 1024,
        temp_dir=str(spill),
    )
    assert list(spill.iterdir()) == []
    exp_t = np.transpose(data, (1, 2, 0))
    with netCDF4.Dataset(dst_t, "r") as ds:
        got_t = np.asarray(ds["tas"][:], dtype=np.float32)
    assert _sha256_array(got_t) == _sha256_array(exp_t)


def test_scan_recover_trace_and_cli(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "healthy.nc"
    _write_monthly_oracle(src, 0, nt=4, ny=8, nx=8)
    clean_scan = scan_file(str(src))
    assert clean_scan["exit_code"] == 0
    assert json.loads(clean_scan["json"])["exit_code"] == 0

    prev = get_log_level()
    with trace_io(level="detailed") as report:
        prof = profile_netcdf_read(str(src), variables=["tas"], level="detailed")
        report.add_profile(prof)
        assert prof["logical_bytes"] == 4 * 8 * 8 * 4
        assert prof["fetched_bytes"] > 0
        lines = [ln for ln in prof["chrome_trace_jsonl"].splitlines() if ln.strip()]
        assert lines
        assert json.loads(lines[0])["ph"] == "X"
    assert get_log_level() == prev
    set_log_level(prev)

    assert cli_main(["scan", "--json", str(src)]) == 0
    rec_out = tmp_path / "recovered.nc"
    rec_json = tmp_path / "report.json"
    rec = recover_file(str(src), str(rec_out), report_path=str(rec_json))
    assert rec["filled_chunks"] == 0
    assert rec_json.is_file()
    assert hasattr(netcdfrust, "trace_io")
