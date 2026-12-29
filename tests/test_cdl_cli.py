"""Tests for pure-Rust CDL dumper (ncdump) and compiler (ncgen) API and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import netcdfrust
from netcdfrust.cli import main as cli_main


def test_cdl_classic_and_cdf5_roundtrip(tmp_path: Path) -> None:
    cdl = """
netcdf weather {
dimensions:
  time = UNLIMITED ;
  x = 3 ;
variables:
  double time(time) ;
    time:units = "days since 2022-01-01 00:00:00" ;
    time:calendar = "proleptic_gregorian" ;
  float temp(time, x) ;
    temp:_FillValue = -999.f ;
// global attributes:
    :title = "station log" ;
data:
  time = 0, 2 ;
  temp = 1.5f, _, 3.5f, 4.5f, 5.5f, 6.5f ;
}
"""
    nc_path = tmp_path / "weather.nc"
    written_fmt = netcdfrust.compile_cdl(cdl, str(nc_path), format="classic")
    assert written_fmt == "classic"

    assert netcdfrust.dump_cdl(str(nc_path), output_format="kind").strip() == "classic"

    header = netcdfrust.dump_cdl(str(nc_path), header_only=True)
    assert "dimensions:" in header
    assert "data:" not in header

    coords_iso = netcdfrust.dump_cdl(str(nc_path), coord_data_only=True, iso_times=True)
    assert '"2022-01-01"' in coords_iso
    assert '"2022-01-03"' in coords_iso
    assert "temp =" not in coords_iso

    dumped = netcdfrust.dump_cdl(str(nc_path), special_attrs=True)
    assert ':_Format = "classic" ;' in dumped

    raw_cdf5 = netcdfrust.compile_cdl(
        """
netcdf wide {
dimensions:
  n = 2 ;
variables:
  uint64 ids(n) ;
data:
  ids = 1ULL, 18446744073709551615ULL ;
}
""",
        format="cdf5",
    )
    assert isinstance(raw_cdf5, bytes)
    cdf5_path = tmp_path / "wide.nc"
    cdf5_path.write_bytes(raw_cdf5)
    assert netcdfrust.dump_cdl(str(cdf5_path), output_format="kind").strip() == "cdf5"


def test_cdl_ncml_and_json_outputs(tmp_path: Path) -> None:
    cdl = """
netcdf hierarchy {
types:
  byte enum flag_t {Ok = 0, Bad = 1} ;
  compound rec_t {
    int id ;
    float pair(2) ;
  } ;
  int(*) vlen_t ;
  opaque(3) raw_t ;
dimensions:
  n = 2 ;
variables:
  flag_t status(n) ;
  rec_t rec(n) ;
  vlen_t seq(n) ;
  raw_t blob(n) ;
  float val(n) ;
    val:_ChunkSizes = 1 ;
    val:_DeflateLevel = 3 ;
    val:_Shuffle = "true" ;
    val:_Fletcher32 = "true" ;
    val:note = "a < b & c" ;
data:
  status = Ok, Bad ;
  rec = {1, {1.f, 2.f}}, {2, {3.f, 4.f}} ;
  seq = {10, 20}, {30} ;
  blob = 0X010203, 0XABCDEF ;
  val = 1.25f, NaNf ;
group: nested {
  dimensions:
    k = 2 ;
  variables:
    int count(k) ;
  data:
    count = 7, 8 ;
}
}
"""
    nc_path = tmp_path / "hierarchy.nc"
    assert netcdfrust.compile_cdl(cdl, str(nc_path), format="netCDF-4") == "netCDF-4"

    ncml = netcdfrust.dump_cdl(str(nc_path), output_format="ncml", special_attrs=True)
    root = ET.fromstring(ncml)
    assert root.tag == "{http://www.unidata.ucar.edu/namespaces/netcdf/ncml-2.2}netcdf"

    payload = json.loads(netcdfrust.dump_cdl(str(nc_path), output_format="json", special_attrs=True))
    assert payload["format"] == "netCDF-4"
    val_var = next(v for v in payload["variables"] if v["name"] == "val")
    assert val_var["storage"]["_Storage"] == "chunked"
    assert val_var["storage"]["_DeflateLevel"] == 3
    assert val_var["data"] == [1.25, "NaN"]
    assert payload["groups"][0]["name"] == "nested"


def test_cli_dump_and_gen_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cdl_in = tmp_path / "input.cdl"
    nc_out = tmp_path / "output.nc"
    cdl_in.write_text(
        """
netcdf cli_demo {
dimensions:
  time = 2 ;
  x = 2 ;
variables:
  int time(time) ;
    time:units = "hours since 2025-01-01 00:00:00" ;
  float a(time, x) ;
data:
  time = 0, 6 ;
  a = 1.5f, 2.5f, 3.5f, 4.5f ;
}
""",
        encoding="utf-8",
    )
    assert cli_main(["gen", str(cdl_in), "-k", "nc3", "-o", str(nc_out)]) == 0
    assert nc_out.exists()

    assert cli_main(["dump", "-k", str(nc_out)]) == 0
    assert capsys.readouterr().out.strip() == "classic"

    assert cli_main(["dump", "-h", "-s", str(nc_out)]) == 0
    out = capsys.readouterr().out
    assert "data:" not in out
    assert ":_Format" in out

    assert cli_main(["dump", "-tc", str(nc_out)]) == 0
    out = capsys.readouterr().out
    assert '"2025-01-01 06:00:00"' in out
    assert "a =" not in out

    assert cli_main(["dump", "-v", "a", "-p", "3,4", "-f", "c", str(nc_out)]) == 0
    out = capsys.readouterr().out
    assert "a(0,0)" in out

    assert cli_main(["dump", "-x", str(nc_out)]) == 0
    ET.fromstring(capsys.readouterr().out)

    assert cli_main(["dump", "--json", str(nc_out)]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "output"

    # Mutually exclusive mode flags return non-zero.
    assert cli_main(["dump", "-x", "--json", str(nc_out)]) == 2

    # Ensure CLI --version does not import numpy or xarray.
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; from netcdfrust.cli import main; main(['--version']); "
            "assert 'numpy' not in sys.modules and 'xarray' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_malformed_cdl_raises_value_error() -> None:
    with pytest.raises(ValueError, match=r"line 2, column"):
        netcdfrust.compile_cdl("netcdf bad {\n  oops\n}")


def test_dump_group_suppresses_root_data_and_json_cli_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    nc4 = pytest.importorskip("netCDF4")
    p = tmp_path / "grouped.nc"
    with nc4.Dataset(p, "w") as ds:
        ds.createDimension("lat", 2)
        v = ds.createVariable("temp", "f4", ("lat",))
        v[:] = [1.0, 2.0]
        g = ds.createGroup("grp")
        gx = g.createVariable("x", "i4", ())
        gx[...] = 42

    dumped = netcdfrust.dump_cdl(str(p), groups=["grp"])
    assert "temp(lat)" in dumped
    assert "temp =" not in dumped
    assert "group: grp" in dumped
    assert "x = 42 ;" in dumped

    assert cli_main(["dump", "-g", "grp", str(p)]) == 0
    cli_out = capsys.readouterr().out
    assert "temp =" not in cli_out
    assert "x = 42 ;" in cli_out

    # Explicit root group "/" keeps root data.
    dumped_root = netcdfrust.dump_cdl(str(p), groups=["/"])
    assert "temp =" in dumped_root

    ncdump_bin = shutil.which("ncdump")
    if ncdump_bin is not None:
        ref = subprocess.run(
            [ncdump_bin, "-g", "grp", str(p)], capture_output=True, text=True, check=True
        ).stdout
        assert ("temp =" in ref) == ("temp =" in dumped)
        assert ("x = 42" in ref) == ("x = 42" in dumped)

    # JSON error output for diff --json / --format json and cf-check --format json.
    missing_a = tmp_path / "missing_a.nc"
    missing_b = tmp_path / "missing_b.nc"
    for argv in (
        ["diff", str(missing_a), str(missing_b), "--json"],
        ["diff", str(missing_a), str(missing_b), "--format", "json"],
        ["cf-check", str(missing_a), "--format", "json"],
    ):
        assert cli_main(argv) == 1
        err_text = capsys.readouterr().err
        err_payload = json.loads(err_text)
        assert "error" in err_payload
        assert err_payload["error"]["type"]
        assert err_payload["error"]["message"]


def test_cli_dump_interactive_tty_guard_and_full_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    nc4 = pytest.importorskip("netCDF4")
    p = tmp_path / "large_tty.nc"
    with nc4.Dataset(p, "w") as ds:
        ds.createDimension("x", 120)
        v = ds.createVariable("big", "i4", ("x",))
        v[:] = list(range(120))

    # Non-TTY (capsys) preserves full ncdump output even when element count > threshold.
    assert cli_main(["dump", "--max-tty-elements", "10", str(p)]) == 0
    non_tty_out = capsys.readouterr().out
    assert "data:" in non_tty_out
    assert "119" in non_tty_out

    # Simulated interactive TTY triggers header-only guard when exceeding threshold.
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert cli_main(["dump", "--max-tty-elements", "10", str(p)]) == 0
    tty_cap = capsys.readouterr()
    assert "dimensions:" in tty_cap.out
    assert "data:" not in tty_cap.out
    assert "interactive TTY guard" in tty_cap.err
    assert "--full-data" in tty_cap.err

    # --full-data bypasses the TTY guard and emits full data.
    assert cli_main(["dump", "--max-tty-elements", "10", "--full-data", str(p)]) == 0
    full_cap = capsys.readouterr()
    assert "data:" in full_cap.out
    assert "119" in full_cap.out
    assert full_cap.err == ""

    # Env var threshold is honored when flag is omitted.
    monkeypatch.setenv("NETCDFRUST_DUMP_MAX_TTY_ELEMENTS", "50")
    assert cli_main(["dump", str(p)]) == 0
    env_cap = capsys.readouterr()
    assert "data:" not in env_cap.out
    assert "limit=50" in env_cap.err

    # -o output file bypasses TTY guard cleanly.
    out_cdl = tmp_path / "out.cdl"
    assert cli_main(["dump", "-o", str(out_cdl), str(p)]) == 0
    assert "119" in out_cdl.read_text(encoding="utf-8")
