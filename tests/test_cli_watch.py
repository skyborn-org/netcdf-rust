"""Tests for ``netcdfx watch`` live SWMR, chunk-ratio, trace_io, and console rendering."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust._console import cell_len
from netcdfrust.cli import main as cli_main
from netcdfrust.cli_watch import WatchConfig, poll_watch_snapshot, render_watch_snapshot, run_watch

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _write_chunked_sample(path: Path, n_time: int, *, cjk_var: bool = False) -> None:
    rng = np.random.default_rng(42 + n_time)
    var_name = "温度_e\u0301_flux" if cjk_var else "tas"
    data = rng.standard_normal((n_time, 4, 4), dtype=np.float32) + 273.15
    ds = xr.Dataset(
        {
            var_name: (
                ("time", "lat", "lon"),
                data,
                {"units": "K", "long_name": "Air temperature 温度"},
            )
        },
        coords={
            "time": ("time", np.arange(n_time, dtype=np.float64)),
            "lat": ("lat", np.linspace(-30.0, 30.0, 4, dtype=np.float32)),
            "lon": ("lon", np.linspace(0.0, 270.0, 4, dtype=np.float32)),
        },
    )
    encoding = {
        var_name: {"chunksizes": (1, 4, 4), "zlib": True, "complevel": 4},
        "time": {"chunksizes": (2,)},
    }
    netcdfrust.to_netcdf(ds, path, format="NETCDF4", unlimited_dims=["time"], encoding=encoding)


def test_watch_config_validation() -> None:
    with pytest.raises(ValueError, match="interval"):
        WatchConfig(path="a.nc", interval=0.0).validate()
    with pytest.raises(ValueError, match="interval"):
        WatchConfig(path="a.nc", interval=float("nan")).validate()
    with pytest.raises(ValueError, match="max_iterations"):
        WatchConfig(path="a.nc", max_iterations=0).validate()
    with pytest.raises(ValueError, match="history_window"):
        WatchConfig(path="a.nc", history_window=0).validate()
    with pytest.raises(ValueError, match="trace_level"):
        WatchConfig(path="a.nc", trace_level="verbose").validate()
    with pytest.raises(ValueError, match="color_mode"):
        WatchConfig(path="a.nc", color_mode="rainbow").validate()


def test_watch_once_json_and_cjk_panel_alignment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    nc_path = tmp_path / "观测_sample.nc"
    _write_chunked_sample(nc_path, n_time=3, cjk_var=True)

    assert cli_main(["watch", str(nc_path), "--once", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["iteration"] == 1
    assert payload["format"] == "NETCDF4"
    assert payload["total_chunks"] > 0
    assert payload["trace_io"] is not None
    assert payload["trace_io"]["decoded_bytes"] > 0
    time_dim = next(d for d in payload["dimensions"] if d["name"] == "time")
    assert time_dim["unlimited"] is True
    assert time_dim["size"] == 3
    var_entry = next(v for v in payload["variables"] if v["name"] == "温度_e\u0301_flux")
    assert var_entry["compression_ratio"] is not None

    # Verify Unicode/CJK panel alignment across widths and plain fallback.
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.delenv("NO_COLOR", raising=False)
    for width in (96, 120):
        assert cli_main(["watch", str(nc_path), "--once", "--width", str(width), "--color", "always"]) == 0
        out = capsys.readouterr().out
        assert "\x1b[38;2;" in out
        for raw_line in out.splitlines():
            assert cell_len(_strip_ansi(raw_line)) == width

        assert cli_main(["watch", str(nc_path), "--once", "--width", str(width), "--plain"]) == 0
        plain = capsys.readouterr().out
        assert "\x1b[" not in plain
        assert "┌" not in plain and "+" in plain
        for raw_line in plain.splitlines():
            assert cell_len(raw_line) == width


def test_watch_simulated_swmr_growth_and_superblock_flags(tmp_path: Path) -> None:
    nc_path = tmp_path / "swmr_sim.nc"
    _write_chunked_sample(nc_path, n_time=2)

    # Set HDF5 v3 superblock consistency_flags = 0x05 (WRITE_ACCESS | SWMR_WRITE_ACCESS)
    # without altering payload to simulate an active SWMR writer.
    raw = bytearray(nc_path.read_bytes())
    assert raw[:8] == b"\x89HDF\r\n\x1a\n"
    if raw[8] == 3:
        raw[11] = 0x05
        nc_path.write_bytes(raw)

    buf = io.StringIO()
    polls = {"count": 0}
    cfg = WatchConfig(
        path=str(nc_path),
        interval=0.25,
        max_iterations=2,
        json_output=True,
        history_window=4,
    )

    def _simulate_swmr_append(_dt: float) -> None:
        polls["count"] += 1
        # Append 2 new time steps, then re-assert SWMR consistency flags if v3.
        ext = xr.Dataset(
            {"tas": (("time", "lat", "lon"), np.full((2, 4, 4), 280.0, dtype=np.float32))},
            coords={
                "time": ("time", np.array([2.0, 3.0], dtype=np.float64)),
                "lat": ("lat", np.linspace(-30.0, 30.0, 4, dtype=np.float32)),
                "lon": ("lon", np.linspace(0.0, 270.0, 4, dtype=np.float32)),
            },
        )
        netcdfrust.to_netcdf(ext, nc_path, mode="a", append_dim="time")
        updated = bytearray(nc_path.read_bytes())
        if updated[:8] == b"\x89HDF\r\n\x1a\n" and updated[8] == 3:
            updated[11] = 0x05
            nc_path.write_bytes(updated)

    rc = run_watch(cfg, stdout=buf, sleep_fn=_simulate_swmr_append)
    assert rc == 0
    assert polls["count"] == 1
    lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    first, second = lines
    assert first["iteration"] == 1
    assert second["iteration"] == 2
    if first["swmr"]["superblock_version"] == 3:
        assert first["swmr"]["swmr_active"] is True
        assert second["swmr"]["swmr_active"] is True
    dim1 = next(d for d in first["dimensions"] if d["name"] == "time")
    dim2 = next(d for d in second["dimensions"] if d["name"] == "time")
    assert dim1["size"] == 2 and dim1["delta"] == 0
    assert dim2["size"] == 4 and dim2["delta"] == 2
    assert dim2["rate_per_s"] is not None and dim2["rate_per_s"] > 0.0
    assert second["file_size_bytes"] >= first["file_size_bytes"]
    assert len(second["throughput_curve_bytes_per_s"]) == 1

    # Verify non-TTY render without clear-screen escape.
    rendered = render_watch_snapshot(second, cfg, file=buf)
    assert "\x1b[2J" not in rendered
    assert "UNLIMITED" in rendered


def test_watch_broken_pipe_and_keyboard_interrupt_clean_exit(tmp_path: Path) -> None:
    nc_path = tmp_path / "pipe_target.nc"
    _write_chunked_sample(nc_path, n_time=2)
    cfg = WatchConfig(path=str(nc_path), once=True, json_output=True)

    class _BrokenStdout(io.StringIO):
        def write(self, s: str) -> int:
            raise BrokenPipeError("simulated EPIPE")

    assert run_watch(cfg, stdout=_BrokenStdout()) == 0

    def _interrupt(_dt: float) -> None:
        raise KeyboardInterrupt()

    buf = io.StringIO()
    loop_cfg = WatchConfig(path=str(nc_path), interval=0.1, once=False, json_output=True)
    assert run_watch(loop_cfg, stdout=buf, sleep_fn=_interrupt) == 0
    assert len(buf.getvalue().splitlines()) == 1


def test_watch_skips_payload_trace_on_tape_medium(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nc_path = tmp_path / "tape_stub.nc"
    _write_chunked_sample(nc_path, n_time=2)

    from netcdfrust import _netcdfrust_rs as rs

    real_open = rs.NcFileHandle.open

    class _TapeHandleProxy:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        @property
        def storage_medium(self) -> str:
            return "tape_or_offline"

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    def _fake_open(*args: object, **kwargs: object) -> _TapeHandleProxy:
        return _TapeHandleProxy(real_open(*args, **kwargs))

    monkeypatch.setattr(rs.NcFileHandle, "open", staticmethod(_fake_open))
    cfg = WatchConfig(path=str(nc_path), once=True, json_output=True)
    snap, _ = poll_watch_snapshot(cfg, iteration=1)
    assert snap["storage_medium"] == "tape_or_offline"
    assert snap["trace_io"] is None
    assert snap["trace_io_skipped"] == "tape_or_offline"


def test_watch_group_scoped_trace_and_negative_delta(tmp_path: Path) -> None:
    import netCDF4

    nc_path = tmp_path / "grouped_watch.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 3)
        root_v = ds.createVariable("root_v", "f8", ("x",))
        root_v[:] = [1.0, 2.0, 3.0]
        grp = ds.createGroup("sub")
        grp.createDimension("t", 2)
        sub_v = grp.createVariable("temp", "f8", ("t",), chunksizes=(2,))
        sub_v[:] = [10.0, 20.0]

    sub_cfg = WatchConfig(path=str(nc_path), group="/sub", variables=("temp",), once=True)
    snap, _ = poll_watch_snapshot(sub_cfg, iteration=1)
    assert [v["name"] for v in snap["variables"]] == ["sub/temp"]
    assert snap["trace_io"] is not None
    assert snap["trace_io"]["logical_bytes"] == 16

    root_cfg = WatchConfig(path=str(nc_path), group="/", variables=("root_v",), once=True)
    root_snap, _ = poll_watch_snapshot(root_cfg, iteration=1)
    assert [v["name"] for v in root_snap["variables"]] == ["root_v"]
    assert root_snap["trace_io"] is not None
    assert root_snap["trace_io"]["logical_bytes"] == 24

    sub_all_cfg = WatchConfig(path=str(nc_path), group="/sub", once=True)
    sub_all_snap, _ = poll_watch_snapshot(sub_all_cfg, iteration=1)
    assert [v["name"] for v in sub_all_snap["variables"]] == ["sub/temp"]

    neg_snap = dict(snap, file_delta_bytes=-128)
    buf = io.StringIO()
    rendered = render_watch_snapshot(neg_snap, sub_cfg, file=buf)
    assert "(-128 B)" in rendered


def test_watch_cli_lazy_startup_probe() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; import netcdfrust.cli; import netcdfrust.cli_watch; "
                "assert not ({'numpy', 'xarray', 'dask', 'pandas'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
