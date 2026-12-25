"""End-to-end tests and differential oracles for HDF5 LZF (32000) and FCIDECOMP (32011) codecs."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust.compat import h5py as ncr_h5py

try:
    import h5py as ref_h5py  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional differential oracle
    ref_h5py = None

try:
    import hdf5plugin as ref_hdf5plugin  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional differential oracle
    ref_hdf5plugin = None


def test_supported_filters_and_registry_expose_lzf_and_fcidecomp() -> None:
    caps = {int(c["id"]): c for c in ncr.supported_filters()}
    assert 32000 in caps
    assert caps[32000]["name"] == "lzf"
    assert caps[32000]["can_read"] is True
    assert caps[32000]["can_write"] is True

    assert 32011 in caps
    assert caps[32011]["name"] == "fcidecomp"
    assert caps[32011]["can_read"] is True
    assert caps[32011]["can_write"] is False

    reg = ncr.FilterRegistry()
    ids = reg.supported_filter_ids()
    assert 32000 in ids
    assert 32011 in ids
    assert reg.has_filter(32000)
    assert reg.has_filter(32011)
    assert reg.filter_name(32000) == "lzf"
    assert reg.filter_name(32011) == "fcidecomp"


@pytest.mark.parametrize(
    ("dtype", "shuffle", "fletcher32"),
    [
        (np.uint8, False, False),
        (np.int16, True, False),
        (np.int32, True, True),
        (np.float32, True, False),
        (np.float64, False, True),
    ],
)
def test_lzf_netcdf_and_h5py_compat_roundtrip(
    tmp_path: pathlib.Path,
    dtype: np.dtype[np.generic],
    shuffle: bool,
    fletcher32: bool,
) -> None:
    arr = (np.arange(13 * 17, dtype=np.float64).reshape(13, 17) * 0.5).astype(dtype)
    ds_in = {"dims": {"y": 13, "x": 17}, "vars": {"v": (("y", "x"), arr)}}
    raw = ncr.to_bytes(
        ds_in,
        encoding={
            "v": {
                "compression": "lzf",
                "shuffle": shuffle,
                "fletcher32": fletcher32,
                "chunksizes": (5, 6),
            }
        },
    )
    with ncr.open(raw) as ds:
        np.testing.assert_array_equal(ds["v"][:], arr)

    h5_path = tmp_path / f"lzf_{np.dtype(dtype).name}.h5"
    with ncr_h5py.File(h5_path, "w") as f:
        f.create_dataset(
            "data",
            data=arr,
            chunks=(5, 6),
            compression="lzf",
            shuffle=shuffle,
            fletcher32=fletcher32,
        )
    with ncr_h5py.File(h5_path, "r") as r:
        dset = r["data"]
        assert dset.compression == "lzf"
        assert dset.shuffle is shuffle
        assert dset.fletcher32 is fletcher32
        np.testing.assert_array_equal(dset[:], arr)


def test_lzf_incompressible_and_numeric_filter_id(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(12345)
    noise = rng.integers(0, 256, size=(9, 11), dtype=np.uint8)
    path = tmp_path / "lzf_noise.h5"
    with ncr_h5py.File(path, "w") as f:
        f.create_dataset("noise", data=noise, chunks=(4, 5), compression=32000)
    with ncr_h5py.File(path, "r") as r:
        assert r["noise"].compression == "lzf"
        np.testing.assert_array_equal(r["noise"][:], noise)


def test_fcidecomp_write_is_rejected_cleanly() -> None:
    arr = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises((ValueError, NotImplementedError, RuntimeError)):
        ncr.to_bytes(
            {"dims": {"y": 4, "x": 4}, "vars": {"v": (("y", "x"), arr)}},
            encoding={"v": {"compression": "fcidecomp", "chunksizes": (4, 4)}},
        )


def test_lzf_differential_oracle_with_h5py(tmp_path: pathlib.Path) -> None:
    if ref_h5py is None:
        pytest.skip("h5py reference oracle not installed")

    arr = np.repeat(np.arange(64, dtype=np.int16).reshape(8, 8), 3, axis=0)
    noise = np.random.default_rng(77).integers(0, 255, size=(11, 13), dtype=np.uint8)

    h5py_path = tmp_path / "from_h5py_lzf.h5"
    with ref_h5py.File(h5py_path, "w") as f:
        f.create_dataset("smooth", data=arr, chunks=(8, 4), compression="lzf", shuffle=True)
        f.create_dataset("noise", data=noise, chunks=(5, 6), compression="lzf")

    with ncr_h5py.File(h5py_path, "r") as r:
        assert r["smooth"].compression == "lzf"
        np.testing.assert_array_equal(r["smooth"][:], arr)
        np.testing.assert_array_equal(r["noise"][:], noise)

    ncr_path = tmp_path / "from_ncr_lzf.h5"
    with ncr_h5py.File(ncr_path, "w") as f:
        f.create_dataset("smooth", data=arr, chunks=(8, 4), compression="lzf", shuffle=True)
        f.create_dataset("noise", data=noise, chunks=(5, 6), compression="lzf")

    with ref_h5py.File(ncr_path, "r") as r:
        assert r["smooth"].compression == "lzf"
        np.testing.assert_array_equal(r["smooth"][:], arr)
        np.testing.assert_array_equal(r["noise"][:], noise)


def test_fcidecomp_differential_oracle_with_hdf5plugin(tmp_path: pathlib.Path) -> None:
    if ref_h5py is None or ref_hdf5plugin is None:
        pytest.skip("h5py/hdf5plugin reference oracle not installed")

    radiance = (np.arange(16 * 16, dtype=np.uint16).reshape(16, 16) * 13) & 0x0FFF
    path = tmp_path / "from_hdf5plugin_fcidecomp.h5"
    with ref_h5py.File(path, "w") as f:
        f.create_dataset(
            "radiance",
            data=radiance,
            chunks=(16, 16),
            **ref_hdf5plugin.FciDecomp(),
        )

    with ncr_h5py.File(path, "r") as r:
        assert r["radiance"].compression == "fcidecomp"
        np.testing.assert_array_equal(r["radiance"][:], radiance)


def test_to_netcdf_and_datatree_accept_numeric_lzf_filter_id(
    tmp_path: pathlib.Path,
) -> None:
    xr = pytest.importorskip("xarray")
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    ds = xr.Dataset({"v": (("y", "x"), arr)})

    nc_path = tmp_path / "num_lzf.nc"
    ncr.to_netcdf(
        ds,
        nc_path,
        encoding={"v": {"chunksizes": (2, 2), "compression": 32000}},
    )
    with ncr.open(nc_path) as r:
        np.testing.assert_array_equal(r["v"][:], arr)

    dt_cls = getattr(xr, "DataTree", None)
    if dt_cls is not None:
        from netcdfrust.mfdatatree import datatree_to_netcdf

        dt = dt_cls(dataset=ds)
        dt_path = tmp_path / "dt_num_lzf.nc"
        datatree_to_netcdf(
            dt,
            dt_path,
            encoding={"/": {"v": {"chunksizes": (2, 2), "compression": 32000}}},
        )
        with ncr.open_datatree(dt_path) as rdt:
            np.testing.assert_array_equal(rdt["v"].values, arr)
