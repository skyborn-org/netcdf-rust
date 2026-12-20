from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr


def test_import_stays_lazy_for_dask_and_xarray() -> None:
    code = (
        "import sys, netcdfrust; "
        "_ = netcdfrust.to_bytes, netcdfrust.to_virtual_references; "
        "assert 'dask' not in sys.modules; "
        "assert 'xarray' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_is_dask_array_duck_type() -> None:
    from netcdfrust.remote import _is_dask_array

    class FakeDask:
        def __dask_graph__(self) -> dict[str, Any]:
            return {}

        def compute(self) -> np.ndarray:
            return np.zeros(2)

    assert _is_dask_array(FakeDask()) is True
    assert _is_dask_array(np.zeros(2)) is False
    assert _is_dask_array([1, 2, 3]) is False


def test_to_bytes_and_bytesio_zero_temp_files(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fail_temp(*args: Any, **kwargs: Any) -> Any:
        calls.append("temp")
        raise AssertionError("temporary disk file must not be created for in-memory serialization")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_temp)
    monkeypatch.setattr(tempfile, "mkstemp", fail_temp)

    arr = np.linspace(0.0, 10.0, 24, dtype=np.float32).reshape(4, 6)
    payload_dict = {
        "dims": {"y": 4, "x": 6},
        "attrs": {"title": "memory"},
        "vars": {"t": (("y", "x"), arr, {"units": "K"})},
    }

    raw = ncr.to_bytes(payload_dict, format="NETCDF4")
    assert raw[:4] == b"\x89HDF"
    assert not calls

    buf = io.BytesIO()
    report = ncr.to_netcdf(payload_dict, buf, format="NETCDF4")
    assert report["bytes_written"] == len(buf.getvalue())
    assert buf.getvalue() == raw
    assert not calls

    with ncr.open_dataset(buf.getvalue()) as ds:
        assert ds.attrs["title"] == "memory"
        np.testing.assert_array_equal(ds["t"].values, arr)


def test_atomic_flag_classic_and_nc4(tmp_path: Path) -> None:
    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    obj = {"dims": {"y": 3, "x": 4}, "vars": {"a": (("y", "x"), arr)}}
    for fmt, name in [("NETCDF4", "a.nc"), ("NETCDF3_CLASSIC", "b.nc")]:
        out = tmp_path / name
        ncr.to_netcdf(obj, out, format=fmt, atomic=True)
        with ncr.open_dataset(out) as ds:
            np.testing.assert_array_equal(ds["a"].values, arr)
        ncr.to_netcdf(obj, out, format=fmt, atomic=False)
        with ncr.open_dataset(out) as ds:
            np.testing.assert_array_equal(ds["a"].values, arr)


def test_compute_false_returns_dask_delayed(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    from dask.delayed import Delayed
    da = pytest.importorskip("dask.array")

    data = da.from_array(np.arange(20, dtype=np.float32).reshape(4, 5), chunks=(2, 5))
    obj = {"dims": {"y": 4, "x": 5}, "vars": {"v": (("y", "x"), data)}}
    out = tmp_path / "delayed.nc"

    delayed = ncr.to_netcdf(obj, out, format="NETCDF4", compute=False)
    assert isinstance(delayed, Delayed)
    assert not out.exists()

    delayed.compute()
    assert out.exists()
    with ncr.open_dataset(out) as ds:
        np.testing.assert_array_equal(ds["v"].values, data.compute())


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_CLASSIC"])
def test_cf_integer_packing_encoding_roundtrip(tmp_path: Path, fmt: str) -> None:
    arr = np.linspace(250.0, 310.0, 64, dtype=np.float64).reshape(8, 8)
    arr[0, 0] = np.nan
    obj = {"dims": {"y": 8, "x": 8}, "vars": {"temp": (("y", "x"), arr)}}
    out = tmp_path / f"packed_{fmt}.nc"
    enc: dict[str, dict[str, Any]] = {
        "temp": {
            "dtype": "int16",
            "scale_factor": 0.01,
            "add_offset": 273.15,
            "_FillValue": -32768,
        }
    }
    if fmt == "NETCDF4":
        enc["temp"].update({"chunksizes": (4, 4), "zlib": True, "complevel": 4, "shuffle": True})
    ncr.to_netcdf(obj, out, format=fmt, encoding=enc)

    with ncr.open_dataset(out, decode_cf=False) as ds:
        raw = ds["temp"].values
        assert raw.dtype == np.int16
        assert raw[0, 0] == -32768
        assert ds["temp"].attrs["scale_factor"] == pytest.approx(0.01)
        assert ds["temp"].attrs["add_offset"] == pytest.approx(273.15)
        unpacked = np.where(raw == -32768, np.nan, raw.astype(np.float64) * 0.01 + 273.15)
        np.testing.assert_allclose(unpacked, arr, atol=0.006, equal_nan=True)

    # Overflow rejected by default; allow_saturate clamps cleanly.
    overflow_obj = {"dims": {"x": 2}, "vars": {"v": (("x",), np.array([0.0, 1000.0]))}}
    with pytest.raises(Exception):
        ncr.to_netcdf(
            overflow_obj,
            tmp_path / f"ovf_{fmt}.nc",
            format=fmt,
            encoding={"v": {"dtype": "int8", "scale_factor": 1.0, "add_offset": 0.0}},
        )
    sat_out = tmp_path / f"sat_{fmt}.nc"
    ncr.to_netcdf(
        overflow_obj,
        sat_out,
        format=fmt,
        encoding={
            "v": {
                "dtype": "int8",
                "scale_factor": 1.0,
                "add_offset": 0.0,
                "allow_saturate": True,
            }
        },
    )
    with ncr.open_dataset(sat_out, decode_cf=False) as ds:
        np.testing.assert_array_equal(ds["v"].values, np.array([0, 127], dtype=np.int8))


def test_virtual_references_kerchunk_nc4_and_classic(tmp_path: Path) -> None:
    arr = np.arange(48, dtype=np.float32).reshape(6, 8)
    obj = {
        "dims": {"y": 6, "x": 8},
        "attrs": {"institution": "test"},
        "vars": {"precip": (("y", "x"), arr, {"units": "mm"})},
    }
    nc4_path = tmp_path / "chunked.nc"
    ncr.to_netcdf(
        obj,
        nc4_path,
        format="NETCDF4",
        encoding={"precip": {"chunksizes": (3, 4), "zlib": True, "complevel": 4, "shuffle": True}},
    )
    refs_json = ncr.to_virtual_references_json(nc4_path, url="s3://bucket/chunked.nc")
    doc = json.loads(refs_json)
    assert doc["version"] == 1
    refs = doc["refs"]
    assert ".zgroup" in refs
    assert json.loads(refs[".zattrs"])["institution"] == "test"
    zarr_meta = json.loads(refs["precip/.zarray"])
    assert zarr_meta["shape"] == [6, 8]
    assert zarr_meta["chunks"] == [3, 4]
    assert zarr_meta["dtype"] == "<f4"
    assert zarr_meta["compressor"]["id"] == "zlib"
    assert zarr_meta["filters"][0]["id"] == "shuffle"
    assert refs["precip/0.0"][0] == "s3://bucket/chunked.nc"
    assert refs["precip/1.1"][2] > 0

    classic_path = tmp_path / "classic.nc"
    ncr.to_netcdf(obj, classic_path, format="NETCDF3_CLASSIC")
    cdoc = ncr.to_virtual_references(classic_path)
    cz = json.loads(cdoc["refs"]["precip/.zarray"])
    assert cz["dtype"] == ">f4"
    off, ln = cdoc["refs"]["precip/0.0"][1], cdoc["refs"]["precip/0.0"][2]
    assert ln == arr.nbytes
    raw_disk = classic_path.read_bytes()[off : off + ln]
    np.testing.assert_array_equal(np.frombuffer(raw_disk, dtype=">f4").reshape(6, 8), arr)
