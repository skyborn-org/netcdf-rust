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
