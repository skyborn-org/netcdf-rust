"""Regression tests for Issue #371: lazy compat metadata, cold import hygiene, and slice parity."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest

import netcdfrust
from netcdfrust import Dataset, NcFileHandle


def _create_multi_group_nc4(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", None)
        ds.createDimension("y", 8)
        ds.createDimension("x", 10)
        for i in range(16):
            ds.setncattr(f"g_attr_{i}", f"global_{i}")

        t = ds.createVariable(
            "temp",
            "f4",
            ("time", "y", "x"),
            zlib=True,
            complevel=2,
            shuffle=True,
            chunksizes=(1, 4, 5),
            fill_value=np.float32(-9999.0),
        )
        arr = np.arange(2 * 8 * 10, dtype=np.float32).reshape(2, 8, 10)
        arr[0, 0, 0] = np.float32(-9999.0)
        t[:] = arr
        t.units = "K"
        t.long_name = "air_temperature"
        for i in range(10):
            t.setncattr(f"extra_{i}", np.int32(i))

        c = ds.createVariable("contig", "f4", ("y", "x"), contiguous=True)
        c[:] = np.linspace(0.0, 79.0, 80, dtype=np.float32).reshape(8, 10)
        c.units = "m s-1"

        sub = ds.createGroup("sub")
        sub.setncattr("sub_note", "nested")
        sv = sub.createVariable("sal", "f8", ("y", "x"), contiguous=True)
        sv[:] = np.arange(80, dtype=np.float64).reshape(8, 10)
        sv.units = "PSU"


def test_compat_lazy_attrs_and_storage_materialize_on_demand(tmp_path: Path) -> None:
    nc_path = tmp_path / "lazy_nc4.nc"
    _create_multi_group_nc4(nc_path)

    with Dataset(nc_path, "r") as ds, netCDF4.Dataset(nc_path, "r") as ref:
        # Global attributes are loaded eagerly; variable attrs & storage stay lazy.
        assert ds.g_attr_0 == "global_0"
        assert ds.g_attr_15 == "global_15"

        v_temp = ds.variables["temp"]
        v_contig = ds.variables["contig"]
        assert v_temp.__dict__["_attrs"] is None
        assert v_temp.__dict__["_storage"] is None
        assert v_contig.__dict__["_attrs"] is None
        assert v_contig.__dict__["_storage"] is None

        # Accessing storage metadata does not force attribute loading.
        assert v_temp.chunking() == [1, 4, 5]
        assert v_temp.filters() == ref.variables["temp"].filters()
        assert v_temp.endian() == ref.variables["temp"].endian()
        assert v_temp.__dict__["_storage"] is not None
        assert v_temp.__dict__["_attrs"] is None

        # Accessing attributes materializes _attrs on demand with exact parity.
        assert set(v_temp.ncattrs()) == set(ref.variables["temp"].ncattrs())
        assert v_temp.units == "K"
        assert v_temp.getncattr("long_name") == "air_temperature"
        assert int(v_temp.extra_9) == 9
        assert v_temp.__dict__["_attrs"] is not None
        assert v_contig.__dict__["_attrs"] is None

        # Masked read materializes _attrs for the read variable only.
        got = v_temp[0]
        expected = ref.variables["temp"][0]
        assert np.ma.isMaskedArray(got)
        assert np.array_equal(np.ma.getmaskarray(got), np.ma.getmaskarray(expected))
        assert np.array_equal(got.compressed(), expected.compressed())

        # Nested group variable lazy loading works identically.
        sv = ds.groups["sub"].variables["sal"]
        assert sv.__dict__["_attrs"] is None
        assert sv.units == "PSU"
        assert np.array_equal(sv[2:6, 1:9], ref.groups["sub"].variables["sal"][2:6, 1:9])


def test_compat_rw_and_append_modes_eagerly_populate_attrs_and_storage(tmp_path: Path) -> None:
    nc_path = tmp_path / "rw_nc4.nc"
    _create_multi_group_nc4(nc_path)

    for mode in ("r+", "a"):
        with Dataset(nc_path, mode) as ds:
            assert ds._handle is None
            v_temp = ds.variables["temp"]
            assert v_temp.__dict__["_attrs"] is not None
            assert v_temp.__dict__["_storage"] is not None
            assert v_temp.units == "K"
            assert v_temp.chunking() == [1, 4, 5]
            filters = v_temp.filters()
            assert filters is not None and filters["zlib"] is True
            v_contig = ds.variables["contig"]
            assert v_contig.__dict__["_attrs"] is not None
            assert v_contig.__dict__["_storage"] is not None
            v_contig.setncattr("edited_mode", mode)

    with netCDF4.Dataset(nc_path, "r") as ref:
        assert ref.variables["contig"].getncattr("edited_mode") == "a"


def test_group_metadata_compat_and_variable_attrs_parity(tmp_path: Path) -> None:
    nc_path = tmp_path / "compat_meta.nc"
    _create_multi_group_nc4(nc_path)

    handle = NcFileHandle.open(str(nc_path))
    for grp in (None, "sub"):
        dims_c, vars_c, gattrs_c, children_c = handle.group_metadata_compat(group_path=grp)
        dims_2, vars_2, gattrs_2, children_2 = handle.group_metadata(
            group_path=grp, schema_version=2
        )
        assert dims_c == dims_2
        assert gattrs_c == gattrs_2
        assert children_c == children_2
        assert len(vars_c) == len(vars_2)
        for (vname, vdims, vshape, vdtype, vudt), v2 in zip(vars_c, vars_2, strict=True):
            assert vname == v2["name"]
            assert list(vdims) == v2["dims"]
            assert list(vshape) == v2["shape"]
            assert vdtype == v2["dtype"]
            assert vudt == v2["udt"]
            lazy_attrs = handle.variable_attrs(vname, group_path=grp)
            assert set(lazy_attrs.keys()) == set(v2["attrs"].keys())
            for k, expected in v2["attrs"].items():
                got = lazy_attrs[k]
                if isinstance(expected, np.ndarray):
                    assert np.array_equal(got, expected)
                else:
                    assert got == expected


def test_local_compat_open_avoids_eager_remote_write_asyncio_imports(tmp_path: Path) -> None:
    nc_path = tmp_path / "cold_import.nc"
    _create_multi_group_nc4(nc_path)

    code = (
        "import sys; "
        "from netcdfrust import Dataset; "
        f"ds = Dataset({str(nc_path)!r}, 'r'); "
        "_ = ds.variables['contig'][1:5, 2:8]; "
        "ds.close(); "
        "forbidden = ['netcdfrust.remote', 'netcdfrust.write', 'asyncio', 'concurrent.futures']; "
        "leaked = [m for m in forbidden if m in sys.modules]; "
        "assert not leaked, f'Unexpected eager imports on local open: {leaked}'"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize("auto_mask", [False, True])
def test_contiguous_and_chunked_slice_direct_uninit_parity(tmp_path: Path, auto_mask: bool) -> None:
    nc_path = tmp_path / "slices_3d.nc"
    data = np.arange(16 * 32 * 48, dtype=np.float32).reshape(16, 32, 48) * np.float32(0.25)
    data[3, 5, 7] = np.float32(-999.0)
    data[10, 20, 30] = np.float32(-888.0)

    with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 16)
        ds.createDimension("y", 32)
        ds.createDimension("x", 48)
        vc = ds.createVariable(
            "contig", "f4", ("t", "y", "x"), contiguous=True, fill_value=np.float32(-999.0)
        )
        vc[:] = data
        vc.missing_value = np.float32(-888.0)

        vk = ds.createVariable(
            "chunked",
            "f4",
            ("t", "y", "x"),
            zlib=True,
            complevel=1,
            shuffle=True,
            chunksizes=(4, 16, 24),
            fill_value=np.float32(-999.0),
        )
        vk[:] = data
        vk.missing_value = np.float32(-888.0)

    slices = [
        slice(None),
        (slice(0, 8), slice(None), slice(None)),
        (slice(2, 14), slice(4, 28), slice(6, 42)),
        (slice(1, 15, 2), slice(0, 32, 3), slice(5, 45, 2)),
    ]
    with Dataset(nc_path, "r") as ds, netCDF4.Dataset(nc_path, "r") as ref:
        ds.set_auto_maskandscale(auto_mask)
        ref.set_auto_maskandscale(auto_mask)
        if auto_mask:
            ds.set_always_mask(True)
        for vname in ("contig", "chunked"):
            for sel in slices:
                got = ds.variables[vname][sel]
                exp = ref.variables[vname][sel]
                assert np.ma.isMaskedArray(got) == np.ma.isMaskedArray(exp)
                if np.ma.isMaskedArray(exp):
                    assert np.array_equal(np.ma.getmaskarray(got), np.ma.getmaskarray(exp))
                    assert np.array_equal(got.compressed(), exp.compressed())
                else:
                    assert np.array_equal(got, exp)
        if auto_mask:
            # Also verify default always_mask=False avoids creating a MaskedArray when unmasked.
            ds.set_always_mask(False)
            unmasked_slice = ds.variables["contig"][0:2, 0:4, 0:4]
            assert not np.ma.isMaskedArray(unmasked_slice)
            masked_slice = ds.variables["contig"][:]
            assert np.ma.isMaskedArray(masked_slice)
            assert int(np.count_nonzero(np.ma.getmaskarray(masked_slice))) == 2
    # Also verify lazy `netcdfrust.dataset.to_netcdf` forwarding still resolves.
    assert callable(netcdfrust.dataset.to_netcdf)
