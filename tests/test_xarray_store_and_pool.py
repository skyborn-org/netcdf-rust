"""Tests for xarray DataStore pickling and bounded open-file handle pooling."""

from __future__ import annotations

import inspect
import pathlib
import pickle
import shutil
import subprocess
import sys
import textwrap

import pytest

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "testdata"


def _fixture(subdir: str, name: str) -> pathlib.Path:
    path = TESTDATA_DIR / subdir / name
    if not path.exists():
        pytest.skip(f"fixture {subdir}/{name} not found")
    return path


def test_entrypoint_open_dataset_parameters_parity() -> None:
    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint, NetcdfRustDataStore

    decode_params = tuple(
        name
        for name, param in inspect.signature(NetcdfRustBackendEntrypoint._decode_store).parameters.items()
        if param.kind == inspect.Parameter.KEYWORD_ONLY
    )
    store_params = tuple(
        name
        for name, param in inspect.signature(NetcdfRustDataStore.__init__).parameters.items()
        if param.kind == inspect.Parameter.KEYWORD_ONLY
    )
    expected = ("filename_or_obj", *decode_params, *store_params)
    actual = NetcdfRustBackendEntrypoint.open_dataset_parameters

    assert len(actual) == len(set(actual)), "open_dataset_parameters must not contain duplicate names"
    assert actual == expected


def test_entrypoint_rejects_unknown_store_kwarg() -> None:
    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint

    entrypoint = NetcdfRustBackendEntrypoint()
    missing_path = "/nonexistent/should_not_be_opened.nc"

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        entrypoint.open_dataset(missing_path, nonexistent_option=True)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        entrypoint.open_groups_as_dict(missing_path, nonexistent_option=True)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        entrypoint.open_datatree(missing_path, nonexistent_option=True)


def test_datastore_pickle_roundtrip() -> None:
    from netcdfrust.xarray_plugin import NetcdfRustDataStore

    path = _fixture("netcdf4", "nc4_compressed.nc")
    store = NetcdfRustDataStore(path)
    clone = pickle.loads(pickle.dumps(store))
    assert list(clone.get_variables()) == list(store.get_variables())
    with pytest.raises(TypeError):
        pickle.dumps(NetcdfRustDataStore(path.read_bytes()))


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_NOFILE is POSIX-only")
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
