"""Tests verifying scoped Rayon thread budgets propagate through PyO3 detach helpers."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import netcdfx
from netcdfrust import _netcdfrust_rs as ext
from netcdfrust.budget import scoped_threads


def _write_chunked_source(path: pathlib.Path, data: np.ndarray, *, format_name: str = "NETCDF4") -> None:
    dims = [("time", int(data.shape[0])), ("y", int(data.shape[1])), ("x", int(data.shape[2]))]
    var_spec: dict[str, object] = {
        "name": "temp",
        "dims": ["time", "y", "x"],
        "dtype": "f8",
        "data": data.tobytes(order="C"),
        "shape": list(data.shape),
        "chunks": [1, 4, 4],
    }
    if format_name == "NETCDF4":
        var_spec["deflate_level"] = 2
    ext.write_netcdf_dataset(
        str(path),
        dims,
        [var_spec],
        format=format_name,
        unlimited_dims=["time"],
    )


def _read_temp(path: pathlib.Path) -> np.ndarray:
    with netcdfx.open(path) as ds:
        return np.asarray(ds["temp"][:], dtype=np.float64)


def test_scoped_threads_and_resource_budget_restore_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_scoped = ext.current_scoped_threads()
    baseline_active = ext.active_rayon_threads()
    assert baseline_scoped is None
    assert baseline_active >= 1

    with scoped_threads(1) as eff:
        assert eff == 1
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1
    assert ext.current_scoped_threads() is None
    assert ext.active_rayon_threads() == baseline_active

    with netcdfx.resource_budget(num_threads=2):
        assert ext.current_scoped_threads() == 2
        assert ext.active_rayon_threads() == 2
        with scoped_threads(1):
            assert ext.current_scoped_threads() == 1
            assert ext.active_rayon_threads() == 1
        assert ext.current_scoped_threads() == 2
        assert ext.active_rayon_threads() == 2
    assert ext.current_scoped_threads() is None
    assert ext.active_rayon_threads() == baseline_active

    with netcdfx.resource_budget({"max_threads": 1}):
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1
    assert ext.current_scoped_threads() is None

    with pytest.raises(RuntimeError, match="boom"):
        with scoped_threads(1):
            assert ext.current_scoped_threads() == 1
            raise RuntimeError("boom")
    assert ext.current_scoped_threads() is None
    assert ext.active_rayon_threads() == baseline_active

    # Memory-only budget must not perturb scoped thread state.
    with netcdfx.resource_budget(max_mem="1MiB"):
        assert ext.current_scoped_threads() is None
        assert ext.active_rayon_threads() == baseline_active

    # Re-entering the same resource_budget instance must preserve outer state on both exits.
    prev = netcdfx.set_num_threads(2)
    try:
        reentrant = netcdfx.resource_budget(num_threads=1)
        with netcdfx.resource_budget(max_mem="2MiB"):
            outer_budget = netcdfx.get_resource_budget()
            assert ext.current_scoped_threads() == 2
            with reentrant:
                assert ext.current_scoped_threads() == 1
                with reentrant:
                    assert ext.current_scoped_threads() == 1
                assert ext.current_scoped_threads() == 1
                assert netcdfx.get_resource_budget() is reentrant.budget
            assert ext.current_scoped_threads() == 2
            assert netcdfx.get_resource_budget() is outer_budget
    finally:
        ext.set_scoped_threads(prev)
    assert ext.current_scoped_threads() is None
    assert netcdfx.get_resource_budget() is None

    # Failures in set_scoped_threads during __enter__ or __exit__ must still reset contextvars.
    real_set_scoped = ext.set_scoped_threads

    def _boom_enter(_n: int | None) -> int | None:
        raise RuntimeError("enter failed")

    monkeypatch.setattr(ext, "set_scoped_threads", _boom_enter)
    with pytest.raises(RuntimeError, match="enter failed"):
        with netcdfx.resource_budget(num_threads=1):
            pass
    assert netcdfx.get_resource_budget() is None
    assert ext.current_scoped_threads() is None

    fail_exit = {"armed": False}

    def _boom_on_exit(n: int | None) -> int | None:
        if fail_exit["armed"]:
            raise RuntimeError("exit failed")
        return real_set_scoped(n)

    monkeypatch.setattr(ext, "set_scoped_threads", _boom_on_exit)
    try:
        with pytest.raises(RuntimeError, match="exit failed"):
            with netcdfx.resource_budget(num_threads=1):
                fail_exit["armed"] = True
    finally:
        real_set_scoped(None)
    assert netcdfx.get_resource_budget() is None
    assert ext.current_scoped_threads() is None


@pytest.mark.parametrize(
    "budget_kind",
    ["scoped_threads", "resource_budget_kw", "resource_budget_map"],
)
def test_thread_budget_constrains_write_ops_concat_rechunk_and_read(
    tmp_path: pathlib.Path,
    budget_kind: str,
) -> None:
    arr_a = np.arange(4 * 8 * 8, dtype=np.float64).reshape(4, 8, 8)
    arr_b = (np.arange(4 * 8 * 8, dtype=np.float64) + 1000.0).reshape(4, 8, 8)
    expected_concat = np.concatenate([arr_a, arr_b], axis=0)

    # Unscoped reference outputs.
    ref_a = tmp_path / "ref_a.nc"
    ref_b = tmp_path / "ref_b.nc"
    ref_concat = tmp_path / "ref_concat.nc"
    ref_rechunk = tmp_path / "ref_rechunk.nc"
    ref_subset = tmp_path / "ref_subset.nc"
    ref_convert = tmp_path / "ref_convert.nc"
    _write_chunked_source(ref_a, arr_a)
    _write_chunked_source(ref_b, arr_b)
    netcdfx.concat_netcdf([str(ref_a), str(ref_b)], str(ref_concat), dim="time")
    netcdfx.rechunk_netcdf(
        str(ref_concat),
        str(ref_rechunk),
        variable_chunks={"temp": [2, 4, 4]},
        max_mem_bytes=256 * 1024,
    )
    netcdfx.subset_netcdf(
        str(ref_concat),
        str(ref_subset),
        variables=["temp"],
        hyperslab={"time": (1, 6, 1)},
    )
    netcdfx.convert_netcdf_kind(str(ref_a), str(ref_convert), "cdf5")

    # Pre-opened handle read inside budget must also honor scoped_threads(1).
    pre_opened = ext.NcFileHandle.open(str(ref_concat))
    assert pre_opened.num_threads is None

    if budget_kind == "scoped_threads":
        ctx = scoped_threads(1)
    elif budget_kind == "resource_budget_kw":
        ctx = netcdfx.resource_budget(num_threads=1)
    else:
        ctx = netcdfx.resource_budget({"max_threads": 1})

    out_a = tmp_path / f"{budget_kind}_a.nc"
    out_b = tmp_path / f"{budget_kind}_b.nc"
    out_concat = tmp_path / f"{budget_kind}_concat.nc"
    out_rechunk = tmp_path / f"{budget_kind}_rechunk.nc"
    out_subset = tmp_path / f"{budget_kind}_subset.nc"
    out_convert = tmp_path / f"{budget_kind}_convert.nc"

    baseline_active = ext.active_rayon_threads()
    with ctx:
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1

        _write_chunked_source(out_a, arr_a)
        _write_chunked_source(out_b, arr_b)
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1

        netcdfx.concat_netcdf([str(out_a), str(out_b)], str(out_concat), dim="time")
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1

        netcdfx.rechunk_netcdf(
            str(out_concat),
            str(out_rechunk),
            variable_chunks={"temp": [2, 4, 4]},
            max_mem_bytes=256 * 1024,
        )
        assert ext.current_scoped_threads() == 1

        netcdfx.subset_netcdf(
            str(out_concat),
            str(out_subset),
            variables=["temp"],
            hyperslab={"time": (1, 6, 1)},
        )
        netcdfx.convert_netcdf_kind(str(out_a), str(out_convert), "cdf5")

        got_pre = np.asarray(pre_opened.read_variable("temp"), dtype=np.float64)
        got_open = _read_temp(out_concat)
        mf_store = ext.MfNcStore.open([str(ref_a), str(ref_b)])
        assert mf_store.flat_threads == 1
        got_mf = np.asarray(
            mf_store.read_concat_slice(
                "temp",
                0,
                [4, 4],
                [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
            ),
            dtype=np.float64,
        )
        assert mf_store.plan_summary()["last_pool_threads"] == 1
        assert ext.current_scoped_threads() == 1
        assert ext.active_rayon_threads() == 1

    assert ext.current_scoped_threads() is None
    assert ext.active_rayon_threads() == baseline_active

    np.testing.assert_array_equal(got_mf, expected_concat)
    np.testing.assert_array_equal(got_pre, expected_concat)
    np.testing.assert_array_equal(got_open, expected_concat)
    np.testing.assert_array_equal(_read_temp(out_rechunk), _read_temp(ref_rechunk))
    np.testing.assert_array_equal(_read_temp(out_subset), _read_temp(ref_subset))
    np.testing.assert_array_equal(_read_temp(out_convert), _read_temp(ref_convert))
