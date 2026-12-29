"""Tests for unified CLI flags and curated Python exports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import netcdfrust
import netcdfrust.internals as nc_internals
from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset


def _make_grid_nc4(path: Path, *, offset: float = 0.0) -> Path:
    with CompatDataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 4)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2025-01-01 00:00:00"
        t[:] = np.array([0.0 + offset, 1.0 + offset], dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.array([-10.0, 0.0, 10.0], dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float32)

        t2m = ds.createVariable("t2m", "f4", ("time", "lat", "lon"), chunksizes=(1, 3, 4))
        t2m.units = "K"
        t2m[:] = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 280.0 + offset

        u10 = ds.createVariable("u10", "f4", ("time", "lat", "lon"), chunksizes=(1, 3, 4))
        u10.units = "m s-1"
        u10[:] = np.arange(24, dtype=np.float32).reshape(2, 3, 4) * 0.5 + offset
    return path


def test_max_mem_iec_and_integer_bytes_across_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = _make_grid_nc4(tmp_path / "f1.nc", offset=0.0)
    f2 = _make_grid_nc4(tmp_path / "f2.nc", offset=2.0)

    # repack
    out_repack = tmp_path / "repacked.nc"
    assert cli_main(["repack", str(f1), "-o", str(out_repack), "--max-mem", "64MiB", "--json"]) == 0
    assert out_repack.is_file()
    capsys.readouterr()

    # cat
    out_cat = tmp_path / "cat.nc"
    assert cli_main(["cat", str(f1), str(f2), "-o", str(out_cat), "--max-mem", "64MiB"]) == 0
    assert out_cat.is_file()
    capsys.readouterr()

    # rechunk
    out_rechunk = tmp_path / "rechunked.nc"
    assert cli_main(["rechunk", str(f1), "-o", str(out_rechunk), "-c", "1,3,4", "--max-mem", "64MiB"]) == 0
    assert out_rechunk.is_file()
    capsys.readouterr()

    # optimize (both IEC string and integer bytes)
    out_opt = tmp_path / "optimized.nc"
    assert (
        cli_main(["optimize", str(f1), "-o", str(out_opt), "--max-mem", "64MiB", "--no-latency", "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["input_path"] == str(f1)
    assert out_opt.is_file()

    out_opt_int = tmp_path / "optimized_int.nc"
    assert (
        cli_main(
            ["optimize", str(f1), "-o", str(out_opt_int), "--max-mem", "67108864", "--no-latency", "--json"]
        )
        == 0
    )
    capsys.readouterr()

    # extract points (IEC --max-mem and preserved single-variable -v/--var)
    assert (
        cli_main(
            ["extract", "points", str(f1), "-v", "t2m", "--point", "0.0,90.0", "--max-mem", "64MiB", "--json"]
        )
        == 0
    )
    ext_payload = json.loads(capsys.readouterr().out)
    assert ext_payload["kind"] == "points"
    assert len(ext_payload["columns"]["value"]) == 2

    # ensemble-mean & ensemble-diff
    out_mean = tmp_path / "mean.nc"
    assert (
        cli_main(["ensemble-mean", str(f1), str(f2), "-o", str(out_mean), "--max-mem", "64MiB", "--json"])
        == 0
    )
    capsys.readouterr()

    out_diff = tmp_path / "diff.nc"
    assert (
        cli_main(["ensemble-diff", str(f2), str(f1), "-o", str(out_diff), "--max-mem", "64MiB", "--json"])
        == 0
    )
    capsys.readouterr()

    # export-parquet (if pyarrow is available)
    pytest.importorskip("pyarrow")
    out_pq = tmp_path / "out.parquet"
    assert cli_main(["export-parquet", str(f1), "-o", str(out_pq), "--max-mem", "64MiB", "--json"]) == 0
    pq_summary = json.loads(capsys.readouterr().out)
    assert pq_summary["rows_written"] > 0
    assert out_pq.is_file()


def test_max_mem_invalid_syntax_errors_cleanly(tmp_path: Path) -> None:
    f1 = _make_grid_nc4(tmp_path / "f1.nc")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["repack", str(f1), "-o", str(tmp_path / "out.nc"), "--max-mem", "not-a-size"])
    assert excinfo.value.code == 2


def test_diff_and_catalog_jobs_and_deprecated_threads_alias(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = _make_grid_nc4(tmp_path / "a.nc")
    f2 = _make_grid_nc4(tmp_path / "b.nc")
    db = tmp_path / "catalog.sqlite"

    # diff with canonical --jobs 2
    assert cli_main(["diff", str(f1), str(f2), "--jobs", "2", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["identical"] is True
    assert "deprecated" not in captured.err.lower()

    # diff with legacy --threads 2 emits stderr warning without corrupting --json stdout
    assert cli_main(["diff", str(f1), str(f2), "--threads", "2", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["identical"] is True
    assert "--threads" in captured.err and "--jobs" in captured.err

    # conflicting --jobs and --threads fails cleanly
    assert cli_main(["diff", str(f1), str(f2), "--jobs", "2", "--threads", "4"]) == 2
    captured = capsys.readouterr()
    assert "conflicting" in captured.err

    # catalog build with canonical --jobs 2
    assert cli_main(["catalog", "build", str(db), str(f1), str(f2), "--jobs", "2", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["total_files"] == 2
    assert "deprecated" not in captured.err.lower()

    # catalog update with legacy --threads 2 emits stderr warning and keeps stdout valid JSON
    assert cli_main(["catalog", "update", str(db), "--threads", "2", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["total_files"] == 2
    assert "--threads" in captured.err and "--jobs" in captured.err


def test_catalog_query_vars_and_var_alias_parity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f1 = _make_grid_nc4(tmp_path / "q1.nc")
    db = tmp_path / "query.sqlite"
    assert cli_main(["catalog", "build", str(db), str(f1)]) == 0
    capsys.readouterr()

    assert cli_main(["catalog", "query", str(db), "-v", "t2m,u10", "--json"]) == 0
    res_short = json.loads(capsys.readouterr().out)

    assert cli_main(["catalog", "query", str(db), "--vars", "t2m,u10", "--json"]) == 0
    res_long = json.loads(capsys.readouterr().out)

    assert cli_main(["catalog", "query", str(db), "--var", "t2m", "--var", "u10", "--json"]) == 0
    res_legacy = json.loads(capsys.readouterr().out)

    assert res_short == res_long == res_legacy == [str(f1.resolve())]


def test_dump_print_kind_alias_and_help_documentation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = _make_grid_nc4(tmp_path / "kind.nc")

    assert cli_main(["dump", "-k", str(f1)]) == 0
    out_short = capsys.readouterr().out

    assert cli_main(["dump", "--kind", str(f1)]) == 0
    out_legacy = capsys.readouterr().out

    assert cli_main(["dump", "--print-kind", str(f1)]) == 0
    out_print_kind = capsys.readouterr().out

    assert cli_main(["--print-kind", str(f1)]) == 0
    out_shortcut = capsys.readouterr().out

    assert out_short == out_legacy == out_print_kind == out_shortcut
    assert "netCDF-4" in out_print_kind

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["dump", "--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "--print-kind" in help_text
    assert "ncdump -k" in help_text


def test_curated_exports_compat_h5py_and_lazy_startup() -> None:
    assert "compat" in netcdfrust.__all__
    assert "compat_h5py" in netcdfrust.__all__
    assert "compat_h5py" in dir(netcdfrust)

    # Moved internals are absent from __all__ and dir(netcdfrust) even after legacy access
    for name in (
        "NcFileHandle",
        "Nc4Editor",
        "ArrowArrayHolder",
        "CooperativeHostLease",
        "LiveRssGovernor",
        "FileHandlePool",
    ):
        assert name not in netcdfrust.__all__
        with pytest.warns(DeprecationWarning, match=name):
            obj = getattr(netcdfrust, name)
        assert obj is getattr(nc_internals, name)
        assert name not in dir(netcdfrust)

    # Lazy startup: importing netcdfrust, netcdfx, or netcdfrust.internals must not import numpy/xarray/compat_h5py
    code = (
        "import sys\n"
        "import netcdfrust, netcdfx, netcdfrust.internals, netcdfrust.cli\n"
        "bad = [m for m in ('numpy', 'xarray', 'dask', 'pandas', 'netcdfrust.compat', 'netcdfrust.compat_h5py') if m in sys.modules]\n"
        "assert not bad, f'eagerly imported: {bad}'\n"
        "assert 'compat_h5py' in netcdfrust.__all__\n"
        "h5 = netcdfrust.compat_h5py\n"
        "assert hasattr(h5, 'File')\n"
        "assert h5 is netcdfrust.compat.h5py\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
