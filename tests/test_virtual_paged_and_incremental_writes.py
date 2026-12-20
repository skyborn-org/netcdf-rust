"""End-to-end tests for virtual dataset aggregation, cloud-optimized paging, and incremental writes."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_import_stays_lazy_for_writer_exports() -> None:
    code = (
        "import sys, netcdfrust; "
        "assert hasattr(netcdfrust, 'to_netcdf'); "
        "assert hasattr(netcdfrust, 'create_virtual_variable'); "
        "assert hasattr(netcdfrust, 'aggregate_netcdf'); "
        "assert 'numpy' not in sys.modules; "
        "assert 'xarray' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_to_netcdf_paged_append_dim_and_region_match_netcdf4(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    nc4 = pytest.importorskip("netCDF4")
    import netcdfrust

    out = tmp_path / "paged_series.nc"
    part1 = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
    part2 = (np.arange(6 * 4, dtype=np.float32) + 100.0).reshape(6, 4)
    patch = (np.arange(2 * 4, dtype=np.float32) + 500.0).reshape(2, 4)

    netcdfrust.to_netcdf(
        {"t": (("time", "x"), part1, {"units": "K"})},
        out,
        mode="w",
        format="NETCDF4",
        unlimited_dims=["time"],
        encoding={"t": {"chunksizes": (2, 4), "zlib": True, "complevel": 3, "shuffle": True}},
        file_space_page_size=65536,
        max_mem_bytes=256 * 1024,
    )
    assert out.stat().st_size % 65536 == 0

    h5stat = shutil.which("h5stat")
    if h5stat is not None:
        res = subprocess.run([h5stat, "-S", str(out)], check=True, capture_output=True, text=True)
        assert "FSPACE_STRATEGY_PAGE" in res.stdout
        assert "65536" in res.stdout

    netcdfrust.to_netcdf(
        {"t": (("time", "x"), part2)},
        out,
        mode="a",
        append_dim="time",
    )
    netcdfrust.to_netcdf(
        {"t": (("time", "x"), patch)},
        out,
        mode="a",
        region={"time": slice(2, 4)},
    )

    with nc4.Dataset(out, "r") as ds:
        assert ds.dimensions["time"].size == 12
        assert ds.variables["t"].units == "K"
        got = np.asarray(ds.variables["t"][:])
    expected = np.concatenate([part1, part2], axis=0)
    expected[2:4, :] = patch
    np.testing.assert_array_equal(got, expected)

    with pytest.raises(ValueError, match="mutually exclusive"):
        netcdfrust.to_netcdf(
            {"t": (("time", "x"), patch)},
            out,
            mode="a",
            append_dim="time",
            region={"time": slice(0, 2)},
        )


def test_virtual_aggregation_and_missing_source_match_netcdf4(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    nc4 = pytest.importorskip("netCDF4")
    import netcdfrust

    paths: list[str] = []
    expected_parts = []
    for m in range(10):
        src = tmp_path / f"month_{m:02d}.nc"
        arr = (np.arange(6, dtype=np.float32).reshape(1, 6) + m * 100.0)
        expected_parts.append(arr)
        netcdfrust.to_netcdf(
            {
                "time": (("time",), np.array([float(m)], dtype=np.float64)),
                "temp": (("time", "x"), arr, {"units": "K"}),
            },
            src,
            encoding={"temp": {"_FillValue": np.float32(-999.0)}},
        )
        paths.append(str(src))

    agg_out = tmp_path / "agg_virtual.nc"
    netcdfrust.aggregate_netcdf(paths, str(agg_out), dim="time", mode="virtual")

    ncdump = shutil.which("ncdump")
    if ncdump is not None:
        hdr = subprocess.run([ncdump, "-h", str(agg_out)], check=True, capture_output=True, text=True)
        assert "time = 10" in hdr.stdout

    expected = np.concatenate(expected_parts, axis=0)
    with nc4.Dataset(agg_out, "r") as ds:
        assert ds.dimensions["time"].size == 10
        assert ds.variables["temp"].units == "K"
        np.testing.assert_array_equal(np.asarray(ds.variables["temp"][:]), expected)

    # Single-variable VDS with missing source falls back to declared fill value.
    single_out = tmp_path / "single_virtual.nc"
    netcdfrust.create_virtual_variable(
        "temp",
        [(paths[0], "temp", [1, 6]), (str(tmp_path / "missing.nc"), "temp", [1, 6])],
        dim="time",
        output=str(single_out),
    )
    with nc4.Dataset(single_out, "r") as ds:
        got = np.asarray(ds.variables["temp"][:])
        np.testing.assert_array_equal(got[0], expected[0])
        assert np.all(np.asarray(ds.variables["temp"][1].filled(-999.0)) == -999.0)


def test_to_netcdf_validates_dims_fill_value_mode_and_chunks_alias(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    import netcdfrust

    out = tmp_path / "validated.nc"
    with pytest.raises(ValueError, match="unsupported write mode"):
        netcdfrust.to_netcdf({"a": (("x",), np.arange(4, dtype=np.float32))}, out, mode="bad")

    with pytest.raises(ValueError, match="dim name"):
        netcdfrust.to_netcdf({"a": (("x", "y"), np.arange(4, dtype=np.float32))}, out)

    with pytest.raises(ValueError, match="conflicting size"):
        netcdfrust.to_netcdf(
            {
                "a": (("x",), np.arange(4, dtype=np.float32)),
                "b": (("x",), np.arange(5, dtype=np.float32)),
            },
            out,
        )

    with pytest.raises(ValueError, match="scalar"):
        netcdfrust.to_netcdf(
            {"a": (("x",), np.arange(4, dtype=np.float32))},
            out,
            encoding={"a": {"_FillValue": [1.0, 2.0]}},
        )

    with pytest.raises(ValueError, match="conflicting 'chunksizes' and 'chunks'"):
        netcdfrust.to_netcdf(
            {"a": (("x",), np.arange(4, dtype=np.float32))},
            out,
            encoding={"a": {"chunksizes": (2,), "chunks": (4,)}},
        )

    netcdfrust.to_netcdf(
        {"a": (("x",), np.arange(4, dtype=np.float32))},
        out,
        encoding={"a": {"chunks": (2,)}},
    )
    assert out.exists()
