"""Tests for unified chunk manifests, Kerchunk export, batched reads, chunk/header cache controls,
attribute encoding provenance, user-block detection, and safety-cap kwargs."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import netcdfrust
from netcdfrust import NetcdfRustBackendEntrypoint, NetcdfRustParser, chunk_manifest, to_kerchunk_refs

netCDF4 = pytest.importorskip("netCDF4")
xr = pytest.importorskip("xarray")


def _make_nc4_fixture(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", 8)
        ds.createDimension("y", 4)
        ds.createDimension("x", 4)
        ds.setncattr_string("nc_str_scalar", "alpha")
        ds.setncattr("nc_char_attr", "beta")
        for idx, name in enumerate(("u", "v", "t")):
            var = ds.createVariable(name, "f4", ("time", "y", "x"), chunksizes=(2, 2, 2), zlib=True)
            data = np.arange(128, dtype=np.float32).reshape(8, 4, 4) + idx * 1000.0
            data[1, 1, 1] = np.nan
            var[:] = data
        sc = ds.createVariable("scalar", "i4", ())
        sc.assignValue(19)


def _make_classic_fixture(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 4)
        fixed = ds.createVariable("fixed", "f4", ("x",))
        fixed[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        for idx in range(4):
            var = ds.createVariable(f"r{idx}", "f4", ("time", "x"))
            var[:] = np.arange(20, dtype=np.float32).reshape(5, 4) + idx * 100.0


def test_lazy_imports_do_not_pull_heavy_deps() -> None:
    code = (
        "import sys, netcdfrust; "
        "assert 'numpy' not in sys.modules; "
        "assert 'xarray' not in sys.modules; "
        "assert 'virtualizarr' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_chunk_manifest_kerchunk_and_parser_cover_nc4_and_classic(tmp_path: Path) -> None:
    nc4 = tmp_path / "sample_nc4.nc"
    classic = tmp_path / "sample_classic.nc"
    _make_nc4_fixture(nc4)
    _make_classic_fixture(classic)

    m4 = chunk_manifest(nc4, variables=["u"])
    assert "u" in m4
    u = m4["u"]
    assert u["layout"] == "chunked"
    assert u["chunks"].dtype.names == ("path", "offset", "length")
    assert len(u["chunks"]) == 16
    assert len(u["filter_masks"]) == 16
    assert u["zarr_codecs"]["compressor"]["id"] == "zlib"

    multi = chunk_manifest([nc4, classic], parallel=True, max_open_files=2)
    assert str(nc4) in multi and str(classic) in multi
    assert multi[str(classic)]["fixed"]["layout"] == "classic_contiguous"
    assert multi[str(classic)]["r0"]["layout"] == "classic_record"
    assert len(multi[str(classic)]["r0"]["chunks"]) == 5

    refs = to_kerchunk_refs(nc4, variables=["u"])
    assert refs["version"] == 1
    assert "u/.zarray" in refs["refs"]
    zarray = json.loads(refs["refs"]["u/.zarray"])
    assert zarray["chunks"] == [2, 2, 2]
    assert zarray["compressor"]["id"] == "zlib"

    parser = NetcdfRustParser(variables=["u"])
    parsed = parser.to_refs(nc4)
    assert parsed["version"] == 1
    assert "u/0.0.0" in parsed["refs"]


def test_read_many_matches_serial_and_handles_collect_errors(tmp_path: Path) -> None:
    nc4 = tmp_path / "batch_nc4.nc"
    _make_nc4_fixture(nc4)

    with netcdfrust.open(nc4) as ds:
        reqs = [
            ("u", (slice(0, 4), slice(None), slice(None, None, -1))),
            ("v", [(0, slice(None), slice(None)), (7, slice(None), slice(None))]),
            ("scalar", None),
        ]
        res = ds.read_many(reqs)
        np.testing.assert_array_equal(res[0], ds["u"][0:4, :, ::-1])
        assert isinstance(res[1], list) and len(res[1]) == 2
        np.testing.assert_array_equal(res[1][0], ds["v"][0, :, :])
        np.testing.assert_array_equal(res[1][1], ds["v"][7, :, :])
        assert int(res[2]) == 19

        collected = ds.read_many([("u", None), ("missing_var", None)], on_error="collect")
        assert isinstance(collected[0], np.ndarray)
        assert isinstance(collected[1], Exception)

        with pytest.raises(Exception):
            ds.read_many([("missing_var", None)], on_error="raise")


def test_chunk_and_header_cache_controls_and_attr_provenance(tmp_path: Path) -> None:
    nc4 = tmp_path / "cache_nc4.nc"
    _make_nc4_fixture(nc4)

    with netcdfrust.open(nc4, max_metadata_cache_bytes=64 * 1024, evict_on_close=True) as ds:
        ds.set_chunk_cache(4 * 1024 * 1024, 521, 0.4)
        got = ds.get_chunk_cache()
        assert got == (4 * 1024 * 1024, 521, 0.4)

        ds["u"].set_var_chunk_cache(2 * 1024 * 1024, 1021, 0.25)
        assert ds["u"].get_var_chunk_cache() == (2 * 1024 * 1024, 1021, 0.25)
        _ = ds["u"][:]
        s1 = ds["u"].chunk_cache_stats()
        assert s1 is not None
        _ = ds["u"][:]
        s2 = ds["u"].chunk_cache_stats()
        assert s2 is not None
        assert s2["misses"] == s1["misses"]
        assert s2["hits"] > s1["hits"]

        auto = ds["v"].auto_size_chunk_cache(0, 1024 * 1024)
        assert auto is not None and auto["max_bytes"] <= 1024 * 1024

        hstats = ds.header_cache_stats()
        assert hstats is not None
        assert hstats["max_bytes"] == 64 * 1024
        assert hstats["evict_on_close"] is True

        meta_char = ds.attribute_metadata("nc_char_attr")
        assert meta_char is not None
        assert meta_char["raw_type"] == "S1"
        meta_str = ds.attribute_metadata("nc_str_scalar")
        assert meta_str is not None
        assert meta_str["raw_type"] == "string"


def test_guess_can_open_detects_user_block_and_xarray_forwards_safety_kwargs(tmp_path: Path) -> None:
    nc4 = tmp_path / "plain.nc"
    _make_nc4_fixture(nc4)
    raw = nc4.read_bytes()
    padded = b"\x00" * 1024 + raw
    padded_path = tmp_path / "with_user_block.bin"
    padded_path.write_bytes(padded)

    ep = NetcdfRustBackendEntrypoint()
    assert ep.guess_can_open(padded) is True
    assert ep.guess_can_open(memoryview(padded)) is True
    assert ep.guess_can_open(io.BytesIO(padded)) is True
    assert ep.guess_can_open(padded_path) is True
    assert ep.guess_can_open(b"\x00" * 1024 + b"NOT_HDF5") is False

    with xr.open_dataset(
        nc4,
        engine="netcdf-rust",
        backend_kwargs={
            "storage_mode": "file",
            "chunk_cache_preemption": 0.5,
            "max_chunk_bytes": 16 * 1024 * 1024,
            "max_object_header_bytes": 8 * 1024 * 1024,
            "max_metadata_cache_bytes": 1024 * 1024,
            "evict_on_close": True,
        },
    ) as xds:
        assert "u" in xds
        assert xds["u"].shape == (8, 4, 4)

    with xr.open_dataset(
        nc4,
        engine="netcdf-rust",
        backend_kwargs={"max_chunk_bytes": 8},
    ) as xds_tiny:
        with pytest.raises(Exception):
            _ = xds_tiny["u"].values
