"""Cross-platform and Windows-live path normalization, Unicode, and overwrite tests."""

from __future__ import annotations

import os
import pathlib
import shutil
import sys

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust.xarray_plugin import FileHandlePool

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _fixture(rel: str) -> pathlib.Path:
    path = REPO_ROOT / rel
    if not path.exists():
        pytest.skip(f"fixture {rel} not found")
    return path


def test_file_handle_pool_discard_normalizes_separators() -> None:
    src = _fixture("testdata/netcdf4/nc4_basic.nc")
    pool = FileHandlePool(max_open_files=4)
    _handle = pool.acquire(
        str(src),
        chunk_cache_bytes=1024 * 1024,
        chunk_cache_slots=16,
        lossy_metadata=False,
    )
    assert len(pool) == 1
    pool.discard(str(src).replace(os.sep, os.altsep or os.sep) + os.sep + ".")
    assert len(pool) == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MAX_PATH and WinError 32 tests")
def test_windows_long_path_unicode_and_atomic_replace(tmp_path: pathlib.Path) -> None:
    src = _fixture("testdata/netcdf4/nc4_basic.nc")

    # (a) >260-char nested directory path.
    nested = tmp_path
    for i in range(10):
        nested = nested / f"deep_directory_segment_{i:02d}_abcdefghijklmnop"
    prefix = "\\\\?\\"
    nested_ext = str(nested) if str(nested).startswith(prefix) else prefix + str(nested)
    os.makedirs(nested_ext, exist_ok=True)
    long_file = nested / "climate_output.nc"
    assert len(str(long_file)) > 260
    shutil.copyfile(src, str(long_file) if str(long_file).startswith(prefix) else prefix + str(long_file))
    with netcdfrust.open(long_file) as ds:
        assert ds.file_format == "NETCDF4"
        assert len(ds.variables) >= 1

    # (b) Unicode directory and filename (CJK, accented, spaces, emoji).
    uni_dir = tmp_path / "气象数据_café naïve 🌊"
    uni_dir.mkdir(parents=True, exist_ok=True)
    uni_file = uni_dir / "样本_résumé.nc"
    shutil.copyfile(src, uni_file)
    with xr.open_dataset(uni_file, engine="netcdf-rust", mask_and_scale=False, decode_times=False) as ds:
        first_var = next(iter(ds.data_vars))
        ref_vals = ds[first_var].values.copy()

    # (c) Open file in reader, overwrite atomically via netcdfrust.to_netcdf
    # (which uses Rust std::fs::rename / FileRenameInfoEx POSIX semantics over
    # FILE_SHARE_DELETE handles), and reopen the replacement.
    updated = xr.Dataset({"temp": (("x",), np.array([1.5, 2.5, 3.5], dtype=np.float32))})
    reader = netcdfrust.open(uni_file)
    try:
        netcdfrust.to_netcdf(updated, uni_file, format="NETCDF4", atomic=True)
    finally:
        reader.close()
    with xr.open_dataset(
        uni_file, engine="netcdf-rust", mask_and_scale=False, decode_times=False
    ) as reopened:
        assert np.array_equal(
            reopened["temp"].values, np.array([1.5, 2.5, 3.5], dtype=np.float32), equal_nan=True
        )

    # (d) Open file in reader, rotate it away via os.rename (requires FILE_SHARE_DELETE
    # and would fail with WinError 32 otherwise), place a replacement at the original
    # path via os.replace, and reopen.
    replacement = uni_dir / "replacement.nc"
    rotated = uni_dir / "rotated.nc"
    shutil.copyfile(src, replacement)
    reader2 = netcdfrust.open(uni_file)
    try:
        os.rename(uni_file, rotated)
        os.replace(replacement, uni_file)
    finally:
        reader2.close()
    with xr.open_dataset(
        uni_file, engine="netcdf-rust", mask_and_scale=False, decode_times=False
    ) as reopened:
        assert np.array_equal(reopened[first_var].values, ref_vals, equal_nan=True)
