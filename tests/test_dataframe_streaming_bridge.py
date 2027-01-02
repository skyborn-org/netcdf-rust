"""Tests for streaming NetCDF -> Arrow / Parquet / GeoParquet / Polars / DuckDB bridge."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import netcdfrust as ncr


def _write_gridded_chunked_nc(path: Path) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", 8)
        ds.createDimension("lat", 4)
        ds.createDimension("lon", 6)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2024-01-01"
        t.calendar = "standard"
        t.axis = "T"
        t[:] = np.arange(8, dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat.standard_name = "latitude"
        lat.axis = "Y"
        lat[:] = np.array([-30.0, -10.0, 10.0, 30.0], dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon.standard_name = "longitude"
        lon.axis = "X"
        lon[:] = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0], dtype=np.float32)

        temp = ds.createVariable(
            "temp",
            "f4",
            ("time", "lat", "lon"),
            chunksizes=(2, 4, 6),
            fill_value=np.float32(-999.0),
        )
        temp.units = "K"
        temp.standard_name = "air_temperature"
        vals = np.arange(8 * 4 * 6, dtype=np.float32).reshape(8, 4, 6) + 250.0
        vals[3, 1, 2] = -999.0
        vals[2, 0, 0] = np.nan
        temp[:] = vals


def _write_dsg_timeseries_nc(path: Path) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.featureType = "timeSeries"
        ds.createDimension("station", 3)
        ds.createDimension("obs", 6)

        sid = ds.createVariable("station_id", "i4", ("station",))
        sid.cf_role = "timeseries_id"
        sid[:] = np.array([101, 202, 303], dtype=np.int32)

        lat = ds.createVariable("lat", "f8", ("station",))
        lat.units = "degrees_north"
        lat.standard_name = "latitude"
        lat[:] = np.array([10.0, 25.0, 60.0], dtype=np.float64)

        lon = ds.createVariable("lon", "f8", ("station",))
        lon.units = "degrees_east"
        lon.standard_name = "longitude"
        lon[:] = np.array([110.0, 120.0, -50.0], dtype=np.float64)

        row_size = ds.createVariable("row_size", "i4", ("station",))
        row_size.sample_dimension = "obs"
        row_size[:] = np.array([2, 3, 1], dtype=np.int32)

        t = ds.createVariable("time", "f8", ("obs",))
        t.units = "days since 2024-01-01"
        t[:] = np.array([0.0, 1.0, 0.0, 1.0, 2.0, 0.0], dtype=np.float64)

        val = ds.createVariable("precip", "f4", ("obs",), fill_value=np.float32(-99.0))
        val.units = "mm"
        val[:] = np.array([1.5, 2.5, -99.0, 4.0, 5.0, 9.0], dtype=np.float32)


def _write_simple_geometry_nc(path: Path) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.createDimension("instance", 2)
        ds.createDimension("node", 2)

        crs = ds.createVariable("crs", "i4", ())
        crs.grid_mapping_name = "latitude_longitude"
        crs.crs_wkt = 'GEOGCS["WGS 84"]'

        gc = ds.createVariable("geom_container", "i4", ())
        gc.geometry_type = "point"
        gc.node_coordinates = "x y"
        gc.grid_mapping = "crs"

        x = ds.createVariable("x", "f8", ("node",))
        x[:] = np.array([110.0, 120.0], dtype=np.float64)
        y = ds.createVariable("y", "f8", ("node",))
        y[:] = np.array([20.0, 30.0], dtype=np.float64)

        val = ds.createVariable("obs_val", "f4", ("instance",))
        val.geometry = "geom_container"
        val.grid_mapping = "crs"
        val[:] = np.array([12.5, 25.0], dtype=np.float32)


def test_gridded_parquet_streaming_and_predicate_pushdown(tmp_path: Path) -> None:
    pa_pq = pytest.importorskip("pyarrow.parquet")

    src = tmp_path / "grid.nc"
    out = tmp_path / "grid.parquet"
    _write_gridded_chunked_nc(src)

    with ncr.resource_budget(max_mem=4096):
        summary = ncr.to_parquet(
            src,
            out,
            variables=["temp"],
            bbox=(10.0, -15.0, 70.0, 15.0),
            time_range=("2024-01-03", "2024-01-06"),
            compression="snappy",
        )
    assert summary["mode"] == "grid"
    assert summary["skipped_chunks"] >= 2
    assert summary["read_chunks"] == 2
    assert summary["rows_written"] == 4 * 2 * 3

    table = pa_pq.read_table(out)
    assert table.num_rows == 24
    # time=3, lat=-10 (idx 1), lon=40 (idx 2) had _FillValue=-999 -> Arrow null
    t_col = table.column("temp").to_pylist()
    assert t_col.count(None) == 1


def test_dsg_timeseries_dictionary_encoding_and_bbox_prune(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")

    src = tmp_path / "dsg.nc"
    _write_dsg_timeseries_nc(src)

    stream = ncr.to_arrow_stream(src, bbox=(100.0, 0.0, 130.0, 40.0), row_group_rows=2)
    reader = pa.RecordBatchReader.from_stream(stream)
    table = reader.read_all()
    assert table.num_rows == 5  # station 303 pruned by bbox
    assert pa.types.is_dictionary(table.schema.field("station_id").type)
    assert table.column("precip").null_count == 1
    assert stream.pushdown_stats()["skipped_chunks"] == 1


def test_geoparquet_wkb_export(tmp_path: Path) -> None:
    pa_pq = pytest.importorskip("pyarrow.parquet")

    src = tmp_path / "geom.nc"
    out = tmp_path / "geom.parquet"
    _write_simple_geometry_nc(src)

    summary = ncr.to_parquet(src, out, mode="geometry")
    assert summary["geoparquet"] is True
    assert summary["rows_written"] == 2
    pf = pa_pq.ParquetFile(out)
    meta = pf.schema_arrow.metadata
    assert meta is not None and b"geo" in meta
    geo = json.loads(meta[b"geo"].decode("utf-8"))
    assert geo["primary_column"] == "geometry"
    assert geo["columns"]["geometry"]["encoding"] == "WKB"
    crs = geo["columns"]["geometry"]["crs"]
    assert isinstance(crs, dict)
    assert crs["type"] == "GeographicCRS"
    assert "WGS 84" in crs["name"]


def test_optional_engines_and_cli_export_parquet(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    src = tmp_path / "grid.nc"
    out = tmp_path / "cli_out.parquet"
    _write_gridded_chunked_nc(src)

    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "export-parquet",
            str(src),
            "-o",
            str(out),
            "-v",
            "temp",
            "--bbox",
            "0,-30,40,10",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout)
    assert info["rows_written"] > 0
    assert out.exists()

    # Optional Polars & DuckDB adapters exercised when installed.
    try:
        import polars  # noqa: F401
    except ImportError:
        pass
    else:
        df = ncr.to_polars(src, variables=["temp"])
        assert df.height == 8 * 4 * 6

    try:
        import duckdb
    except ImportError:
        pass
    else:
        con = duckdb.connect()
        ncr.register_duckdb(con, "nc_grid", src, variables=["temp"])
        count = con.execute("SELECT COUNT(*) FROM nc_grid").fetchone()[0]
        assert count == 8 * 4 * 6
        con.close()


def test_dsg_indexed_ragged_duplicate_sample_and_unknown_var(tmp_path: Path) -> None:
    import ctypes
    import netCDF4

    src = tmp_path / "dsg_idx.nc"
    with netCDF4.Dataset(src, "w", format="NETCDF4") as ds:
        ds.featureType = "timeSeries"
        ds.createDimension("station", 2)
        ds.createDimension("obs", 2)
        sid = ds.createVariable("station_id", "i4", ("station",))
        sid.cf_role = "timeseries_id"
        sid[:] = np.array([1, 2], dtype=np.int32)
        idx = ds.createVariable("stationIndex", "i4", ("obs",))
        idx.instance_dimension = "station"
        # Two rows mapping to instance 0 and instance 1 (plus test unknown var guard).
        idx[:] = np.array([0, 1], dtype=np.int32)
        val = ds.createVariable("temp", "f4", ("obs",))
        val[:] = np.array([10.0, 20.0], dtype=np.float32)

    with pytest.raises(ValueError, match="not found"):
        ncr.to_arrow_stream(src, variables=["nonexistent"])

    class ArrowArray(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_int64),
            ("null_count", ctypes.c_int64),
            ("offset", ctypes.c_int64),
            ("n_buffers", ctypes.c_int64),
            ("n_children", ctypes.c_int64),
            ("buffers", ctypes.POINTER(ctypes.c_void_p)),
            ("children", ctypes.POINTER(ctypes.c_void_p)),
            ("dictionary", ctypes.c_void_p),
            ("release", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
            ("private_data", ctypes.c_void_p),
        ]

    class ArrowArrayStream(ctypes.Structure):
        _fields_ = [
            ("get_schema", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)),
            ("get_next", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ArrowArray))),
            ("get_last_error", ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)),
            ("release", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
            ("private_data", ctypes.c_void_p),
        ]

    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    stream = ncr.to_arrow_stream(src, variables=["temp"], row_group_rows=4)
    cap = stream.__arrow_c_stream__()
    ptr = ctypes.pythonapi.PyCapsule_GetPointer(cap, b"arrow_array_stream")
    st_c = ArrowArrayStream.from_address(ptr)
    while True:
        ar = ArrowArray()
        assert st_c.get_next(ptr, ctypes.byref(ar)) == 0
        if not bool(ar.release):
            break
        for ci in range(ar.n_children):
            child = ArrowArray.from_address(ar.children[ci])
            assert child.length == ar.length
        ar.release(ctypes.byref(ar))


def test_lazy_import_hygiene_excludes_dataframe_engines() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, netcdfrust; "
                "assert not ({'pyarrow','polars','duckdb','numpy','xarray','dask'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


def _write_dsg_orthogonal_nc(path: Path, *, time_len: int = 5) -> dict[str, np.ndarray]:
    import netCDF4

    temp_vals = np.array(
        [[10.0 * s + float(t) for t in range(time_len)] for s in range(3)],
        dtype=np.float32,
    )
    if time_len >= 5:
        temp_vals[1, 2] = -999.0
        temp_vals[2, 4] = np.nan

    humidity_vals = np.array(
        [[50.0 + 5.0 * s + 0.5 * float(t) for s in range(3)] for t in range(time_len)],
        dtype=np.float64,
    )

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.featureType = "timeSeries"
        ds.createDimension("station", 3)
        ds.createDimension("time", time_len)

        sid = ds.createVariable("station_id", "i4", ("station",))
        sid.cf_role = "timeseries_id"
        sid[:] = np.array([101, 202, 303], dtype=np.int32)

        lat = ds.createVariable("lat", "f8", ("station",))
        lat.units = "degrees_north"
        lat.standard_name = "latitude"
        lat[:] = np.array([10.0, 25.0, 60.0], dtype=np.float64)

        lon = ds.createVariable("lon", "f8", ("station",))
        lon.units = "degrees_east"
        lon.standard_name = "longitude"
        lon[:] = np.array([110.0, 120.0, -50.0], dtype=np.float64)

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "days since 2024-01-01"
        t_var[:] = np.arange(time_len, dtype=np.float64)

        temp = ds.createVariable("temp", "f4", ("station", "time"), fill_value=np.float32(-999.0))
        temp.units = "degC"
        temp[:] = temp_vals

        hum = ds.createVariable("humidity", "f8", ("time", "station"))
        hum.units = "%"
        hum[:] = humidity_vals

    return {"temp": temp_vals, "humidity": humidity_vals}


def test_dsg_orthogonal_multidim_streaming_and_bbox_prune(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")

    src = tmp_path / "dsg_orth.nc"
    arrays = _write_dsg_orthogonal_nc(src, time_len=5)

    for rg in (2, 4, 5, 7, 64):
        stream = ncr.to_arrow_stream(src, row_group_rows=rg)
        table = pa.RecordBatchReader.from_stream(stream).read_all()
        assert table.num_rows == 15
        assert pa.types.is_dictionary(table.schema.field("station_id").type)
        assert table.column("station_id").to_pylist() == [101] * 5 + [202] * 5 + [303] * 5
        assert table.column("time").to_pylist() == [0.0, 1.0, 2.0, 3.0, 4.0] * 3

        got_temp = table.column("temp").to_pylist()
        assert got_temp[1 * 5 + 2] is None  # _FillValue=-999.0
        assert got_temp[2 * 5 + 4] is None  # NaN -> Arrow null
        for idx, expected in enumerate(arrays["temp"].ravel()):
            if idx in (7, 14):
                assert got_temp[idx] is None
            else:
                assert got_temp[idx] == pytest.approx(float(expected))

        expected_hum = arrays["humidity"].T.ravel().tolist()
        assert table.column("humidity").to_pylist() == pytest.approx(expected_hum)

    # Full table helper and variable subset selection.
    full_tbl = ncr.to_arrow_table(src, variables=["temp"])
    assert full_tbl.num_rows == 15
    assert "temp" in full_tbl.schema.names
    assert "time" not in full_tbl.schema.names
    assert "humidity" not in full_tbl.schema.names

    # Prune middle station (lat=25, lon=120) so sample ranges contain a gap.
    pruned_stream = ncr.to_arrow_stream(src, bbox=(-60.0, 0.0, 115.0, 70.0), row_group_rows=4)
    pruned = pa.RecordBatchReader.from_stream(pruned_stream).read_all()
    assert pruned.num_rows == 10
    assert pruned.column("station_id").to_pylist() == [101] * 5 + [303] * 5
    assert pruned.column("time").to_pylist() == [0.0, 1.0, 2.0, 3.0, 4.0] * 2
    assert pruned_stream.pushdown_stats()["skipped_chunks"] == 1

    # Zero-length element dimension streams 0 rows with full schema intact.
    zero_src = tmp_path / "dsg_orth_zero.nc"
    _write_dsg_orthogonal_nc(zero_src, time_len=0)
    zero_tbl = ncr.to_arrow_table(zero_src)
    assert zero_tbl.num_rows == 0
    assert {"station_id", "time", "temp", "humidity"}.issubset(set(zero_tbl.schema.names))
