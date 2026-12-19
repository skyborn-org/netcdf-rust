"""Regression tests for slicing, dtype reporting, pickling and bounded handle pooling."""

from __future__ import annotations

import io
import pathlib
import pickle
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import netcdfrust

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "testdata"


def _fixture(subdir: str, name: str) -> pathlib.Path:
    path = TESTDATA_DIR / subdir / name
    if not path.exists():
        pytest.skip(f"fixture {subdir}/{name} not found")
    return path


def test_bool_index_rejected() -> None:
    from netcdfrust.dataset import normalize_basic_key

    with pytest.raises(IndexError):
        normalize_basic_key(True, (3,))
    with pytest.raises(IndexError):
        normalize_basic_key(np.bool_(False), (3,))


def test_text_stream_rejected() -> None:
    with pytest.raises(TypeError, match="binary"):
        netcdfrust.open(io.StringIO("not netcdf"))


def test_vlen_and_string_hyperslab() -> None:
    path = _fixture("netcdf4", "nc4_descendant_unlimited.nc")
    with netcdfrust.open(path) as ds:
        labels = ds["labels"]
        full = labels[:]
        np.testing.assert_array_equal(labels[1:3], full[1:3])
        assert labels[::-1].shape == full[::-1].shape
        seqs = ds["sequences"]
        assert seqs.dtype == np.dtype("object")
        np.testing.assert_array_equal(seqs[0][()], np.array([7, 8], dtype=np.int32))
        assert seqs[1:3].shape == (2,)


def test_datastore_pickle_roundtrip() -> None:
    from netcdfrust.xarray_plugin import NetcdfRustDataStore

    path = _fixture("netcdf4", "nc4_compressed.nc")
    store = NetcdfRustDataStore(path)
    clone = pickle.loads(pickle.dumps(store))
    assert list(clone.get_variables()) == list(store.get_variables())
    with pytest.raises(TypeError):
        pickle.dumps(NetcdfRustDataStore(path.read_bytes()))


def test_bounded_pool_under_low_nofile(tmp_path: pathlib.Path) -> None:
    src = _fixture("netcdf4", "nc4_compressed.nc")
    paths = []
    for i in range(300):
        dst = tmp_path / f"f{i}.nc"
        shutil.copyfile(src, dst)
        paths.append(str(dst))
    code = textwrap.dedent(
        """
        import resource, sys
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        import xarray as xr
        import netcdfrust
        from netcdfrust import xarray_plugin
        paths = sys.argv[1:]
        dss = [xr.open_dataset(p, engine="netcdf-rust") for p in paths]
        for ds in dss:
            name = next(iter(ds.data_vars))
            ds[name].values
        assert len(xarray_plugin._POOL) <= xarray_plugin._POOL.max_open_files <= 64
        netcdfrust.clear_file_cache()
        assert len(xarray_plugin._POOL) == 0
        dss[0][next(iter(dss[0].data_vars))].values
        """
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code, *paths], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
