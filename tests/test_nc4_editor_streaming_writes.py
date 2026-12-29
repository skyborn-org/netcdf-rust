"""Tests for eager Nc4Editor-backed NetCDF-4 / NetCDF-4 Classic Dataset writes."""

from __future__ import annotations

import pathlib
import time
import tracemalloc

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import _netcdfrust_rs as ext

netCDF4 = pytest.importorskip("netCDF4")


@pytest.mark.parametrize("mode", ["w", "x", "a"])
@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF4_CLASSIC"])
def test_new_nc4_dataset_attaches_live_editor_without_staging(
    tmp_path: pathlib.Path,
    mode: str,
    fmt: str,
) -> None:
    path = tmp_path / f"eager_{mode}_{fmt}.nc"
    with ncr.Dataset(path, mode, format=fmt) as ds:
        assert path.is_file(), "NetCDF-4 file should be created eagerly on disk"
        assert ds._editor is not None
        ds.createDimension("time", None)
        ds.createDimension("x", 4)
        tvar = ds.createVariable("time", "f8", ("time",))
        v1 = ds.createVariable("temp", "f4", ("time", "x"), chunksizes=(1, 4))
        v2 = ds.createVariable("pres", "f4", ("time", "x"), chunksizes=(1, 4))

        for step in range(3):
            tvar[step] = float(step * 10)
            v1[step, :] = np.arange(4, dtype=np.float32) + np.float32(step)
            v2[step, :] = np.arange(4, dtype=np.float32) * np.float32(2.0) + np.float32(step)

        assert tvar._staged_data is None
        assert v1._staged_data is None
        assert v2._staged_data is None
        assert len(ds.dimensions["time"]) == 3
        assert v1.shape == (3, 4)
        assert v2.shape == (3, 4)

    with netCDF4.Dataset(path, "r") as nc:
        assert nc.data_model == fmt
        assert nc.dimensions["time"].isunlimited()
        assert len(nc.dimensions["time"]) == 3
        np.testing.assert_array_equal(nc["time"][:], np.array([0.0, 10.0, 20.0]))
        for step in range(3):
            np.testing.assert_array_equal(
                nc["temp"][step, :], np.arange(4, dtype=np.float32) + np.float32(step)
            )
            np.testing.assert_array_equal(
                nc["pres"][step, :], np.arange(4, dtype=np.float32) * np.float32(2.0) + np.float32(step)
            )


def test_clobber_false_and_mode_x_preserve_existing_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "existing.nc"
    sentinel = b"EXISTING_CONTENT_DO_NOT_TRUNCATE"
    path.write_bytes(sentinel)

    with pytest.raises(FileExistsError):
        ncr.Dataset(path, "x", format="NETCDF4")
    assert path.read_bytes() == sentinel

    with pytest.raises(FileExistsError):
        ncr.Dataset(path, "w", clobber=False, format="NETCDF4")
    assert path.read_bytes() == sentinel

    with pytest.raises(FileExistsError):
        ext.Nc4Editor.create(str(path), format="NETCDF4", clobber=False)
    assert path.read_bytes() == sentinel

    bad_path = tmp_path / "bad_fmt.nc"
    with pytest.raises(ValueError, match="NETCDF4"):
        ext.Nc4Editor.create(str(bad_path), format="NETCDF3_CLASSIC")
    assert not bad_path.exists()


@pytest.mark.parametrize("mode", ["w", "x", "a"])
def test_sync_visibility_and_open_readback(tmp_path: pathlib.Path, mode: str) -> None:
    path = tmp_path / f"sync_readback_{mode}.nc"
    with ncr.Dataset(path, mode, format="NETCDF4") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 5)
        v = ds.createVariable("field", "f4", ("time", "x"), chunksizes=(1, 5))
        s = ds.createVariable("sibling", "i4", ("time", "x"), chunksizes=(1, 5))

        row0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        row1 = np.array([6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float32)
        v[0, :] = row0
        v[1, :] = row1
        ds.sync()

        # Concurrent read handle observes synced slices before close.
        with netCDF4.Dataset(path, "r") as reader:
            assert reader["field"].shape == (2, 5)
            assert reader["sibling"].shape == (2, 5)
            np.testing.assert_array_equal(reader["field"][0, :], row0)
            np.testing.assert_array_equal(reader["field"][1, :], row1)

        # Read-back directly from open Dataset returns exact values without staging.
        np.testing.assert_array_equal(v[0, :], row0)
        np.testing.assert_array_equal(v[1, :], row1)
        assert v._staged_data is None
        assert s._staged_data is None

        # Continue writing after sync and read-back.
        row2 = np.array([11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float32)
        v[2, :] = row2
        s[2, :] = np.array([10, 20, 30, 40, 50], dtype=np.int32)

    with netCDF4.Dataset(path, "r") as reader:
        assert reader["field"].shape == (3, 5)
        np.testing.assert_array_equal(reader["field"][2, :], row2)
        np.testing.assert_array_equal(reader["sibling"][2, :], np.array([10, 20, 30, 40, 50], dtype=np.int32))


def test_append_history_applied_on_sync_and_close(tmp_path: pathlib.Path) -> None:
    p1 = tmp_path / "hist_close.nc"
    with ncr.Dataset(p1, "w", format="NETCDF4", append_history="pipeline-step-1") as ds:
        ds.createDimension("x", 2)
        v = ds.createVariable("v", "f4", ("x",))
        v[:] = [1.0, 2.0]
    with netCDF4.Dataset(p1, "r") as nc:
        assert "pipeline-step-1" in str(nc.getncattr("history"))

    p2 = tmp_path / "hist_sync_idempotent.nc"
    with ncr.Dataset(p2, "x", format="NETCDF4", append_history=True) as ds:
        ds.history = "prior-entry"
        ds.createDimension("x", 2)
        v = ds.createVariable("v", "f4", ("x",))
        v[:] = [3.0, 4.0]
        ds.sync()
        ds.sync()
    with netCDF4.Dataset(p2, "r") as nc:
        lines = str(nc.getncattr("history")).splitlines()
        assert len(lines) == 2
        assert "netcdfrust.Dataset" in lines[0]
        assert lines[1] == "prior-entry"


def test_nc4_classic_model_rules_enforced(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "classic_rules.nc"
    with ncr.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 4)

        with pytest.raises(ValueError, match="unlimited"):
            ds.createDimension("time2", None)

        with pytest.raises(ValueError, match="groups"):
            ds.createGroup("sub")

        with pytest.raises(ValueError, match="groups"):
            ds.createVariable("sub/v", "f4", ("x",))

        with pytest.raises(ValueError, match="record dimension must be first"):
            ds.createVariable("bad_order", "f4", ("x", "time"))

        for bad_dt in ("u1", "u2", "u4", "u8", "i8", str):
            with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
                ds.createVariable(f"bad_{bad_dt}", bad_dt, ("x",))

        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.createCompoundType(np.dtype([("a", "<i4")]), "cmp")
        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.createEnumType(np.int8, "en", {"a": 0})
        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.createVLType(np.int32, "vl")

        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.setncattr("u8_attr", np.uint8(7))
        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.setncattr("i64_attr", np.int64(7))
        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ds.setncattr("multi_str", ["a", "b"])

        # Valid classic variable & attributes succeed.
        ds.title = "classic-ok"
        v = ds.createVariable("temp", "f4", ("time", "x"), zlib=True, complevel=2, chunksizes=(1, 4))
        v.units = "K"
        v[0, :] = np.array([273.0, 274.0, 275.0, 276.0], dtype=np.float32)

    with netCDF4.Dataset(path, "r") as nc:
        assert nc.data_model == "NETCDF4_CLASSIC"
        assert nc.title == "classic-ok"
        np.testing.assert_array_equal(
            nc["temp"][0, :], np.array([273.0, 274.0, 275.0, 276.0], dtype=np.float32)
        )


def test_diskless_and_classic_formats_remain_on_staging_path(tmp_path: pathlib.Path) -> None:
    with ncr.Dataset("in_memory.nc", "w", format="NETCDF4", diskless=True, persist=False) as ds_mem:
        assert ds_mem._editor is None
        ds_mem.createDimension("x", 3)
        v = ds_mem.createVariable("v", "f4", ("x",))
        v[:] = [1.0, 2.0, 3.0]
        raw = ds_mem.close()
        assert isinstance(raw, memoryview) and len(raw) > 0

    for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"):
        cpath = tmp_path / f"{fmt}.nc"
        with ncr.Dataset(cpath, "w", format=fmt) as ds_c:
            assert ds_c._editor is None
            ds_c.createDimension("x", 3)
            vc = ds_c.createVariable("v", "f4", ("x",))
            vc[:] = [1.0, 2.0, 3.0]
        with netCDF4.Dataset(cpath, "r") as nc:
            assert nc.data_model == fmt
            np.testing.assert_array_equal(nc["v"][:], np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_set_fill_off_and_filters_on_eager_nc4(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nofill_filters.nc"
    with ncr.Dataset(path, "w", format="NETCDF4") as ds:
        assert ds._editor is not None
        ds.set_fill_off()
        ds.createDimension("time", None)
        ds.createDimension("x", 4)
        v = ds.createVariable(
            "q",
            "f4",
            ("time", "x"),
            chunksizes=(1, 4),
            zlib=True,
            complevel=3,
            shuffle=True,
            fletcher32=True,
            significant_digits=3,
        )
        v[0, :] = np.array([1.23456, 2.34567, 3.45678, 4.56789], dtype=np.float32)

    with netCDF4.Dataset(path, "r") as nc:
        flts = nc["q"].filters()
        assert flts["zlib"] is True
        assert flts["shuffle"] is True
        assert flts["fletcher32"] is True
        assert int(nc["q"].getncattr("_QuantizeBitGroomNumberOfSignificantDigits")) == 3


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF4_CLASSIC"])
def test_unlimited_1000_step_memory_and_linear_timing(
    tmp_path: pathlib.Path,
    fmt: str,
) -> None:
    path = tmp_path / f"sim_1000_{fmt}.nc"
    n_steps = 1000
    ny, nx = 32, 64
    total_payload_bytes = 2 * n_steps * ny * nx * 4  # 16 MiB across two float32 variables
    slab_a = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
    slab_b = slab_a * np.float32(0.5)

    tracemalloc.start()
    try:
        with ncr.Dataset(path, "w", format=fmt) as ds:
            assert ds._editor is not None
            ds.createDimension("time", None)
            ds.createDimension("y", ny)
            ds.createDimension("x", nx)
            va = ds.createVariable("temp", "f4", ("time", "y", "x"), chunksizes=(1, ny, nx))
            vb = ds.createVariable("pres", "f4", ("time", "y", "x"), chunksizes=(1, ny, nx))

            early_start = time.perf_counter()
            for t in range(100):
                va[t, :, :] = slab_a + np.float32(t)
                vb[t, :, :] = slab_b + np.float32(t)
            early_elapsed = time.perf_counter() - early_start

            for t in range(100, n_steps - 100):
                va[t, :, :] = slab_a + np.float32(t)
                vb[t, :, :] = slab_b + np.float32(t)

            late_start = time.perf_counter()
            for t in range(n_steps - 100, n_steps):
                va[t, :, :] = slab_a + np.float32(t)
                vb[t, :, :] = slab_b + np.float32(t)
            late_elapsed = time.perf_counter() - late_start

            assert va._staged_data is None
            assert vb._staged_data is None
            assert va.shape == (n_steps, ny, nx)
            assert vb.shape == (n_steps, ny, nx)

        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Peak Python memory stays bounded far below total written dataset size (16 MiB).
    assert peak_bytes < total_payload_bytes // 8, (
        f"peak Python allocation {peak_bytes} exceeded bound {total_payload_bytes // 8}"
    )
    # Per-step timing stays near-linear (no quadratic data-copy slowdown as unlimited dim grows).
    assert late_elapsed < max(early_elapsed * 5.0, 0.25), (
        f"late 100 steps ({late_elapsed:.3f}s) regressed quadratically vs early 100 steps ({early_elapsed:.3f}s)"
    )

    with netCDF4.Dataset(path, "r") as nc:
        assert nc.data_model == fmt
        assert nc["temp"].shape == (n_steps, ny, nx)
        assert nc["pres"].shape == (n_steps, ny, nx)
        for sample in (0, 500, n_steps - 1):
            np.testing.assert_array_equal(nc["temp"][sample, :, :], slab_a + np.float32(sample))
            np.testing.assert_array_equal(nc["pres"][sample, :, :], slab_b + np.float32(sample))


def test_nc4_editor_reuses_global_heap_collection_and_rolls_over(tmp_path: pathlib.Path) -> None:
    """Multiple variables share one active 4 KiB GCOL collection and roll over cleanly when full."""
    path_compact = tmp_path / "compact_gcol.nc"
    with ncr.Dataset(path_compact, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 2)
        ds.createDimension("x", 4)
        for i in range(12):
            v = ds.createVariable(f"v{i}", "f4", ("t", "x"))
            v[:] = np.full((2, 4), float(i), dtype=np.float32)

    raw_compact = path_compact.read_bytes()
    assert raw_compact.count(b"GCOL") == 1, "expected 12 small DIMENSION_LISTs to share 1 GCOL"

    with netCDF4.Dataset(path_compact, "r") as nc:
        for i in range(12):
            assert nc[f"v{i}"].dimensions == ("t", "x")
            np.testing.assert_array_equal(nc[f"v{i}"][:], np.full((2, 4), float(i), dtype=np.float32))

    # Overflow the 4 KiB collection with vlen string attributes and verify rollover.
    path_rollover = tmp_path / "rollover_gcol.nc"
    payloads = {f"note_{i}": f"{i:02d}_" + ("x" * 500) for i in range(12)}
    with ncr.Dataset(path_rollover, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("data", "f4", ("x",))
        v[:] = np.arange(4, dtype=np.float32)
        for k, val in payloads.items():
            ds.setncattr(k, [val, val[::-1]])

    raw_rollover = path_rollover.read_bytes()
    assert raw_rollover.count(b"GCOL") >= 2

    with netCDF4.Dataset(path_rollover, "r") as nc:
        assert nc["data"].dimensions == ("x",)
        np.testing.assert_array_equal(nc["data"][:], np.arange(4, dtype=np.float32))
        for k, val in payloads.items():
            assert list(nc.getncattr(k)) == [val, val[::-1]]
