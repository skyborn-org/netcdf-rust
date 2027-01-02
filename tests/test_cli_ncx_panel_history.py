"""Tests for the ncx CLI entrypoint, shortcut dispatch, blueprint panel UI, and CF-1.12 history."""

from __future__ import annotations

import importlib.metadata
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust._console import ColorDepth, Console, Panel, Text, cell_len
from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_UTC_HIST_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: ncx ")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _create_rich_nc4(path: Path) -> None:
    with CompatDataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.12"
        ds.title = "Global atmospheric radiation and surface flux sample"
        ds.history = "2026-01-01T00:00:00Z: upstream_model --grid=ne30 --output=initial_state.nc"
        ds.createDimension("time", None)
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 4)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2025-01-01 00:00:00"
        t.calendar = "standard"
        t[:] = np.array([0.0, 1.0], dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.array([-30.0, 0.0, 30.0], dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float32)

        sw = ds.createVariable(
            "surface_downwelling_shortwave_flux_in_air",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=4,
            shuffle=True,
            chunksizes=(1, 3, 4),
            fill_value=np.float32(-9999.0),
        )
        sw.units = "W m-2"
        sw.long_name = "Surface Downwelling Shortwave Flux in Air under All-Sky Conditions"
        sw.standard_name = "surface_downwelling_shortwave_flux_in_air"
        arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 100.0
        arr[0, 1, 2] = -9999.0
        sw[:] = arr

        obs = ds.createGroup("obs")
        obs.createDimension("station", 2)
        st = obs.createVariable("station_temp", "f4", ("station",))
        st[:] = np.array([288.5, 291.25], dtype=np.float32)
        surface = obs.createGroup("surface")
        surface.createDimension("s", 1)
        sf = surface.createVariable("flag", "i4", ("s",))
        sf[:] = np.array([1], dtype=np.int32)


def test_ncx_entrypoint_and_lazy_import() -> None:
    scripts = {ep.name: ep.value for ep in importlib.metadata.entry_points(group="console_scripts")}
    assert scripts.get("ncx") == "netcdfrust.cli:main"
    assert scripts.get("netcdf-rust") == "netcdfrust.cli:main"
    assert scripts.get("netcdfx") == "netcdfrust.cli:main"

    exe = shutil.which("ncx")
    assert exe is not None, "ncx console script not found on PATH"
    ver = subprocess.run([exe, "--version"], check=True, capture_output=True, text=True)
    assert ver.stdout.strip() == f"netcdf-rust {netcdfrust.__version__}"

    lazy_probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; from netcdfrust import cli; "
                "assert not ({'numpy', 'xarray', 'dask', 'pandas'} & set(sys.modules)); "
                "assert callable(cli.main)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert lazy_probe.returncode == 0


def test_ncx_shortcut_dispatch_and_cdl_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    nc_file = tmp_path / "dispatch_sample.nc"
    _create_rich_nc4(nc_file)

    exe = shutil.which("ncx")
    assert exe is not None

    # Standalone -h / --help prints CLI help.
    for help_flag in ("-h", "--help"):
        help_res = subprocess.run([exe, help_flag], capture_output=True, text=True, check=True)
        assert "usage:" in help_res.stdout
        assert "info" in help_res.stdout and "dump" in help_res.stdout

    # ncx <file> routes to info blueprint panel.
    assert cli_main([str(nc_file)]) == 0
    info_out = capsys.readouterr().out
    assert "surface_downwelling_shortwave_flux_in_air" in info_out
    assert "NETCDF4" in info_out
    assert "\x1b[" not in info_out  # non-TTY capsys falls back to no ANSI

    # ncx -h <file> and ncdump flags dispatch to canonical CDL/NcML/kind dump without boxes or ANSI.
    for flag_args, expected in (
        (["-h", str(nc_file)], "dimensions:"),
        (["-c", str(nc_file)], "time = 0., 1. ;"),
        (["-k", str(nc_file)], "netCDF-4"),
        (["-s", str(nc_file)], ":_Format"),
        (["-x", str(nc_file)], "<netcdf"),
        (["-v", "lat", str(nc_file)], "lat = -30"),
        (["-g", "obs", str(nc_file)], "group: obs"),
        (["-t", str(nc_file)], "2025-01-01"),
        (["-ct", str(nc_file)], "2025-01-02"),
        (["-p", "3,4", str(nc_file)], "variables:"),
        (["-l", "60", str(nc_file)], "dimensions:"),
    ):
        assert cli_main(flag_args) == 0
        out = capsys.readouterr().out
        assert expected in out, f"missing {expected!r} for {flag_args}"
        assert "\x1b[" not in out
        for box_ch in ("┌", "─", "┐", "│", "└", "┘"):
            assert box_ch not in out

    # Header-only -h <file> must omit data section.
    assert cli_main(["-h", str(nc_file)]) == 0
    hdr_out = capsys.readouterr().out
    assert "data:" not in hdr_out

    # --json stays strict structured JSON.
    assert cli_main(["info", str(nc_file), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["format"] == "NETCDF4"
    assert "surface_downwelling_shortwave_flux_in_air" in parsed["variables"]


def test_console_downsampling_unicode_and_cell_len(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cell_len("abc") == 3
    assert cell_len("温度") == 4
    assert cell_len("e\u0301") == 1

    sample = Panel([Text("温度 e\u0301 ", "data_var").append("long_identifier_token", "coord")], title="demo")

    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    tc_out = Console(width=44, color_mode="always").render(sample)
    assert "\x1b[38;2;" in tc_out

    monkeypatch.delenv("COLORTERM", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    c256_out = Console(width=44, color_mode="always").render(sample)
    assert "\x1b[38;5;" in c256_out

    monkeypatch.setenv("TERM", "xterm")
    c16_out = Console(width=44, color_mode="always").render(sample)
    assert "\x1b[" in c16_out and "\x1b[38;" not in c16_out

    monkeypatch.setenv("NO_COLOR", "1")
    no_color_out = Console(file=io.StringIO(), width=44, color_mode="auto").render(sample)
    assert "\x1b[" not in no_color_out

    monkeypatch.delenv("NO_COLOR", raising=False)
    tty_buf = io.StringIO()
    assert Console(file=tty_buf, width=44, color_mode="auto").color_depth == ColorDepth.NONE

    ascii_out = Console(width=44, plain=True).render(sample)
    assert "\x1b[" not in ascii_out
    assert "+" in ascii_out and "|" in ascii_out
    assert "┌" not in ascii_out and "│" not in ascii_out

    # Right border alignment holds even with wide CJK and combining marks.
    for line in _strip_ansi(tc_out).splitlines():
        assert cell_len(line) == 44


def test_cross_width_panel_alignment_and_anti_truncation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    nc_file = tmp_path / "panel_widths.nc"
    _create_rich_nc4(nc_file)

    for width in (80, 100, 120, 160):
        # Colored UTF-8 rendering check
        monkeypatch.setenv("COLORTERM", "truecolor")
        monkeypatch.delenv("NO_COLOR", raising=False)
        assert cli_main(["info", str(nc_file), "--values", "--width", str(width), "--color", "always"]) == 0
        colored = capsys.readouterr().out
        assert "\x1b[38;2;" in colored
        assert "..." not in _strip_ansi(colored)

        lines = colored.splitlines()
        assert lines, f"empty output for width={width}"
        for raw_line in lines:
            vis = _strip_ansi(raw_line)
            assert cell_len(vis) == width, f"width mismatch at {width}: {cell_len(vis)} ({vis!r})"
            if vis.startswith("│"):
                assert vis.endswith("│")
                # Color must never bleed past padding onto right border.
                assert "\x1b[0m" in raw_line
                last_reset = raw_line.rfind("\x1b[0m")
                last_sgr = raw_line.rfind("\x1b[")
                assert last_reset == last_sgr or raw_line.endswith("\x1b[0m")

        # Full identifiers, shapes, dtypes, and nested group paths preserved intact.
        plain_view = _strip_ansi(colored)
        unboxed = "\n".join(
            ln[2:-2].strip() if ln.startswith("│") and ln.endswith("│") else ln
            for ln in plain_view.splitlines()
        )
        normalized = re.sub(r"\s+", " ", unboxed)
        for token in (
            "surface_downwelling_shortwave_flux_in_air",
            "float32",
            "(2, 3, 4)",
            "UNLIMITED",
            "All-Sky Conditions",
            "upstream_model",
            "/obs",
            "/surface",
        ):
            assert token in normalized, f"missing {token!r} at width={width}"

        # Plain ASCII rendering check
        assert cli_main(["info", str(nc_file), "--values", "--width", str(width), "--plain"]) == 0
        plain_out = capsys.readouterr().out
        assert "\x1b[" not in plain_out
        assert "..." not in plain_out
        for pline in plain_out.splitlines():
            assert cell_len(pline) == width

    # -o output file automatically falls back to plain ASCII without ANSI.
    txt_out = tmp_path / "info_panel.txt"
    assert cli_main(["info", str(nc_file), "-o", str(txt_out), "--width", "100"]) == 0
    saved = txt_out.read_text(encoding="utf-8")
    assert "\x1b[" not in saved
    assert "+" in saved and "┌" not in saved


def test_cli_transforms_default_history_and_opt_out(tmp_path: Path) -> None:
    secret_dir = tmp_path / "private_host_dir" / "nested_proj"
    secret_dir.mkdir(parents=True)
    in_a = secret_dir / "alpha_input.nc"
    in_b = secret_dir / "beta_input.nc"

    for idx, p in enumerate((in_a, in_b)):
        ds = xr.Dataset(
            {"tas": (("time", "x"), np.full((2, 4), float(idx + 1), dtype=np.float32))},
            coords={"time": [idx * 2, idx * 2 + 1], "x": [0, 1, 2, 3]},
            attrs={"history": "2020-01-01T00:00:00Z: original_creator"},
        )
        netcdfrust.to_netcdf(ds, p, format="NETCDF4", unlimited_dims=["time"])

    out_dir = tmp_path / "secret_output_dir"
    out_dir.mkdir()

    cases = [
        ("cat", ["cat", str(in_a), str(in_b), "-o", str(out_dir / "cat_out.nc")]),
        ("subset", ["subset", str(in_a), "-o", str(out_dir / "sub_out.nc"), "-v", "tas"]),
        ("convert", ["convert", str(in_a), "-o", str(out_dir / "conv_out.nc"), "-k", "cdf5"]),
        ("rechunk", ["rechunk", str(in_a), "-o", str(out_dir / "rch_out.nc"), "-c", "1,2"]),
        ("copy", ["copy", str(in_a), "-o", str(out_dir / "copy_out.nc"), "-k", "nc4"]),
        ("repack", ["repack", str(in_a), "-o", str(out_dir / "rep_out.nc"), "-k", "nc4", "-d", "2"]),
    ]

    for subcmd, argv in cases:
        out_path = Path(argv[argv.index("-o") + 1])
        assert cli_main(argv) == 0
        with netcdfrust.open(out_path) as ds:
            hist = str(ds.attrs["history"])
        lines = hist.splitlines()
        assert len(lines) == 2, f"{subcmd}: {hist!r}"
        assert _UTC_HIST_RE.match(lines[0]), f"{subcmd}: bad prefix {lines[0]!r}"
        assert f": ncx {subcmd}" in lines[0]
        assert lines[1] == "2020-01-01T00:00:00Z: original_creator"
        assert "private_host_dir" not in hist
        assert "nested_proj" not in hist
        assert "secret_output_dir" not in hist
        assert out_path.name in lines[0]

        # --no-history preserves original history unmodified.
        no_hist_out = out_dir / f"nohist_{out_path.name}"
        nh_argv = list(argv)
        nh_argv[nh_argv.index("-o") + 1] = str(no_hist_out)
        nh_argv.append("--no-history")
        assert cli_main(nh_argv) == 0
        with netcdfrust.open(no_hist_out) as ds:
            assert ds.attrs["history"] == "2020-01-01T00:00:00Z: original_creator"

    # Backwards-compatible cat --append-history flag remains accepted.
    compat_cat = out_dir / "cat_compat.nc"
    assert cli_main(["cat", str(in_a), str(in_b), "-o", str(compat_cat), "--append-history"]) == 0
    with netcdfrust.open(compat_cat) as ds:
        assert _UTC_HIST_RE.match(str(ds.attrs["history"]).splitlines()[0])


def test_library_writes_default_and_history_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset({"v": (("x",), np.array([1.0, 2.0], dtype=np.float32))})

    # Default library writes must remain non-invasive.
    monkeypatch.delenv("NETCDFRUST_APPEND_HISTORY", raising=False)
    plain_nc = tmp_path / "lib_plain.nc"
    netcdfrust.to_netcdf(ds, plain_nc, format="NETCDF4")
    with netcdfrust.open(plain_nc) as h:
        assert "history" not in h.attrs

    # Explicit append_history=True and custom string on to_netcdf.
    opt_nc = tmp_path / "lib_opt.nc"
    netcdfrust.to_netcdf(ds, opt_nc, format="NETCDF4", append_history=True)
    with netcdfrust.open(opt_nc) as h:
        assert re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: netcdfrust\.to_netcdf$", str(h.attrs["history"])
        )

    custom_nc = tmp_path / "lib_custom.nc"
    netcdfrust.to_netcdf(ds, custom_nc, format="NETCDF4", append_history="custom pipeline v1")
    with netcdfrust.open(custom_nc) as h:
        assert h.attrs["history"] == "custom pipeline v1"

    # Env opt-in NETCDFRUST_APPEND_HISTORY=1 with explicit append_history=False override.
    monkeypatch.setenv("NETCDFRUST_APPEND_HISTORY", "1")
    env_nc = tmp_path / "lib_env.nc"
    netcdfrust.to_netcdf(ds, env_nc, format="NETCDF4")
    with netcdfrust.open(env_nc) as h:
        assert "netcdfrust.to_netcdf" in str(h.attrs["history"])

    override_nc = tmp_path / "lib_override.nc"
    netcdfrust.to_netcdf(ds, override_nc, format="NETCDF4", append_history=False)
    with netcdfrust.open(override_nc) as h:
        assert "history" not in h.attrs

    # compat.Dataset(..., "w") default non-invasive vs opt-in + sync idempotency.
    monkeypatch.delenv("NETCDFRUST_APPEND_HISTORY", raising=False)
    compat_plain = tmp_path / "compat_plain.nc"
    with CompatDataset(compat_plain, "w", format="NETCDF4") as cds:
        cds.createDimension("x", 2)
        v = cds.createVariable("v", "f4", ("x",))
        v[:] = [1.0, 2.0]
    with netcdfrust.open(compat_plain) as h:
        assert "history" not in h.attrs

    compat_opt = tmp_path / "compat_opt.nc"
    with CompatDataset(compat_opt, "w", format="NETCDF4", append_history=True) as cds:
        cds.history = "seed"
        cds.createDimension("x", 2)
        v = cds.createVariable("v", "f4", ("x",))
        v[:] = [1.0, 2.0]
        cds.sync()
    with netcdfrust.open(compat_opt) as h:
        lines = str(h.attrs["history"]).splitlines()
        assert len(lines) == 2
        assert "netcdfrust.Dataset" in lines[0]
        assert lines[1] == "seed"


def test_console_text_wrap_hanging_indent_and_cjk_header_width() -> None:
    from netcdfrust._console import Column, Table

    # Unbreakable token wrapping with hanging_indent never overflows width.
    for width, indent in ((20, 10), (16, 8), (12, 8), (8, 4)):
        for sample in ("x" * 35, "hi " + "x" * 35, "前导 " + "汉" * 18):
            wrapped = Text(sample).wrap(width, hanging_indent=indent)
            assert wrapped
            for idx, line in enumerate(wrapped):
                w = cell_len(line.plain())
                assert w <= width, f"line {idx} overflowed width={width}: {w} ({line.plain()!r})"

    # Table._render_stacked uses cell_len(col.header) for wide headers so wrapped lines stay <= width.
    tbl = Table(
        [Column("变量名称", min_width=24), Column("数值", no_wrap=True)],
        [[Text("surface_downwelling_shortwave_flux_in_air_long_token"), Text("1.0")]],
    )
    rendered = tbl.render_texts(24)
    assert rendered
    for line in rendered:
        assert cell_len(line.plain()) <= 24
    # Continuation lines indent by 4 + cell_len("变量名称") = 12 cells (not 4 + len = 8).
    wrapped_desc_lines = [
        ln.plain() for ln in rendered if "surface_" in ln.plain() or ln.plain().startswith(" " * 12)
    ]
    assert len(wrapped_desc_lines) >= 2
    assert wrapped_desc_lines[1].startswith(" " * 12)

    # Large unbreakable token wraps in O(L) without overflowing width.
    long_wrapped = Text("a" * 20000).wrap(20, hanging_indent=10)
    assert len(long_wrapped) == 1999  # 20 + 1998 * 10
    assert all(cell_len(ln.plain()) <= 20 for ln in long_wrapped)
    assert "".join(ln.plain().lstrip() for ln in long_wrapped) == "a" * 20000


def test_sanitize_history_path_strips_url_userinfo() -> None:
    from netcdfrust.cli import _sanitize_history_path

    assert _sanitize_history_path("https://user:secret@example.com/?token=x") == "example.com"
    assert _sanitize_history_path("https://user:secret@example.com/dir/data.nc?token=x") == "data.nc"
    assert _sanitize_history_path("s3://ak:sk@bucket/") == "bucket"
    assert _sanitize_history_path("simplecache::https://user:secret@example.com/?token=x") == "example.com"
    assert _sanitize_history_path("zip://inner.nc::https://user:secret@example.com/") == "inner.nc"
    assert _sanitize_history_path("/var/data/private_dir/sample.nc") == "sample.nc"
    assert _sanitize_history_path(r"C:\private_dir\sample.nc") == "sample.nc"
