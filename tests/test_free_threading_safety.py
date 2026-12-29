"""Concurrency and PEP 703 free-threading safety tests for ``_netcdfrust_rs``."""

from __future__ import annotations

import pathlib
import sys
import threading
import warnings

import numpy as np
import pytest
import xarray as xr

FIXTURE_NC4 = pathlib.Path(__file__).resolve().parent.parent / "testdata" / "netcdf4" / "nc4_compressed.nc"
FIXTURE_NC3 = pathlib.Path(__file__).resolve().parent.parent / "testdata" / "classic" / "simple_xy.nc"


def _pick_numeric_var(handle) -> tuple[str, tuple[int, ...]]:
    _dims, vars_meta, _attrs, _children = handle.group_metadata(None)
    for name, _vdims, shape, dtype_str, _vattrs, _chunks in vars_meta:
        if dtype_str in {"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"} and all(
            s > 0 for s in shape
        ):
            return name, tuple(int(s) for s in shape)
    raise AssertionError("fixture contains no non-empty numeric variable")


def test_gil_stays_disabled_on_free_threaded_python() -> None:
    """Importing ``_netcdfrust_rs`` must keep the GIL disabled with no RuntimeWarning."""
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if is_gil_enabled is None or is_gil_enabled():
        pytest.skip("interpreter is running with the GIL enabled")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        import netcdfrust  # noqa: F401
        import netcdfrust._netcdfrust_rs  # noqa: F401

    assert sys._is_gil_enabled() is False


def test_concurrent_file_handle_and_indexing_reads() -> None:
    """Shared ``NcFileHandle`` reads, slices, outer/vectorized indexing stay bit-exact under threads."""
    from netcdfrust._netcdfrust_rs import NcFileHandle

    handle = NcFileHandle.open(str(FIXTURE_NC4))
    var_name, shape = _pick_numeric_var(handle)
    ref_full = handle.read_variable(var_name)

    rev_axes = [("s", None, None, -1) for _ in shape]
    ref_rev = handle.read_outer(var_name, rev_axes)

    slice_sel = [(True, 0, s, 1) for s in shape]
    ref_slice = handle.read_slice(var_name, slice_sel)

    vec_idx = np.arange(min(shape[0], 4), dtype=np.int64)
    vec_axes = [("v", vec_idx)] + [("s", None, None, 1) for _ in shape[1:]]
    ref_vec = handle.read_vectorized(var_name, vec_axes, [len(vec_idx)])

    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker(tid: int) -> None:
        try:
            barrier.wait()
            for step in range(12):
                mode = (tid + step) % 5
                if mode == 0:
                    np.testing.assert_array_equal(handle.read_variable(var_name), ref_full)
                elif mode == 1:
                    np.testing.assert_array_equal(handle.read_slice(var_name, slice_sel), ref_slice)
                elif mode == 2:
                    np.testing.assert_array_equal(handle.read_outer(var_name, rev_axes), ref_rev)
                elif mode == 3:
                    np.testing.assert_array_equal(
                        handle.read_vectorized(var_name, vec_axes, [len(vec_idx)]),
                        ref_vec,
                    )
                else:
                    assert handle.group_metadata(None)[1]
                    assert handle.chunk_manifest(var_name) is not None
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent NcFileHandle errors: {errors!r}"


def test_concurrent_xarray_and_mf_store_reads() -> None:
    """Shared xarray datasets, ``MfNcStore``, and frozen reports work safely across threads."""
    from netcdfrust._netcdfrust_rs import MfNcStore, compare_netcdf, lint_cf

    fixture = FIXTURE_NC4 if FIXTURE_NC4.is_file() else FIXTURE_NC3
    assert fixture.is_file()
    store = MfNcStore.open([str(fixture), str(fixture)], collect_manifests=True)
    meta = store.metadata()
    vars_meta = meta[0][3]
    var_name = None
    shape: tuple[int, ...] = ()
    for name, _vdims, vshape, dtype_str, _vattrs, _chunks in vars_meta:
        if dtype_str in {"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"} and all(
            s > 0 for s in vshape
        ):
            var_name = name
            shape = tuple(int(s) for s in vshape)
            break
    assert var_name is not None

    axes = [("s", None, None, 1) for _ in shape]
    ref_concat = store.read_concat_slice(var_name, 0, [shape[0], shape[0]], axes)
    diff_report = compare_netcdf(str(fixture), str(fixture))
    lint_report = lint_cf(str(fixture))

    with xr.open_dataset(str(fixture), engine="netcdf-rust") as ds:
        ref_xr = ds[var_name].values.copy()
        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(8):
                    mode = (tid + step) % 5
                    if mode == 0:
                        np.testing.assert_array_equal(ds[var_name].values, ref_xr)
                    elif mode == 1:
                        got = store.read_concat_slice(var_name, 0, [shape[0], shape[0]], axes)
                        np.testing.assert_array_equal(got, ref_concat)
                    elif mode == 2:
                        np.testing.assert_array_equal(store.read_file_slice(step % 2, var_name, axes), ref_xr)
                    elif mode == 3:
                        assert diff_report.identical is True
                        assert lint_report.cf_version
                    else:
                        assert store.plan_summary()["files_scanned"] == 2
                        assert len(store.chunk_manifests()) == 2
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"concurrent xarray/MfNcStore/report errors: {errors!r}"
