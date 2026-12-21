"""Tests for cross-file chunk work-stealing, direct scatter, and parity."""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np
import pytest

import netcdfrust
from netcdfrust import _netcdfrust_rs as ext

netCDF4 = pytest.importorskip("netCDF4")


def _write_nc4_chunked(
    path: pathlib.Path,
    data: np.ndarray,
    *,
    time_vals: np.ndarray,
    chunksizes: tuple[int, ...],
    fill_value: float | int | None = None,
    fill_mode: bool = True,
    sparse_only_first: bool = False,
    dims: tuple[str, ...] = ("time", "lat", "lon"),
    dtype: str = "f4",
    complevel: int = 1,
    shuffle: bool = True,
    extra_attrs: dict[str, object] | None = None,
) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        if not fill_mode:
            nc.set_fill_off()
        for name, size in zip(dims, data.shape, strict=True):
            nc.createDimension(name, size)
        tvar = nc.createVariable(dims[0], "f8", (dims[0],))
        tvar.units = "days since 2020-01-01 00:00:00"
        tvar[:] = time_vals
        kwargs: dict[str, object] = {"chunksizes": chunksizes}
        if complevel > 0:
            kwargs["zlib"] = True
            kwargs["complevel"] = complevel
            kwargs["shuffle"] = shuffle
        if fill_value is not None:
            kwargs["fill_value"] = fill_value
        var = nc.createVariable("field", dtype, dims, **kwargs)
        if extra_attrs:
            for k, v in extra_attrs.items():
                setattr(var, k, v)
        if sparse_only_first:
            var[:1] = data[:1]
        else:
            var[:] = data


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def test_mf_concat_unit_stride_cropped_strided_reversed_and_parity(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    n_files = 4
    t_per = 3
    ny, nx = 10, 14
    paths: list[str] = []
    parts: list[np.ndarray] = []

    for i in range(n_files):
        p = tmp_path / f"chunk_{i:02d}.nc"
        arr = rng.normal(loc=float(i * 10), scale=2.0, size=(t_per, ny, nx)).astype(np.float32)
        _write_nc4_chunked(
            p,
            arr,
            time_vals=np.arange(i * t_per, (i + 1) * t_per, dtype=np.float64),
            chunksizes=(1, 4, 5),  # intentionally non-aligned with (10, 14)
        )
        paths.append(str(p))
        parts.append(arr)

    expected = np.concatenate(parts, axis=0)
    file_lens = [t_per] * n_files

    for threads in (1, 2, 4):
        store = ext.MfNcStore.open(paths, num_threads=threads)
        assert store.flat_threads == threads

        # Full unit-stride read.
        got_full = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
            )
        )
        assert np.array_equal(got_full, expected, equal_nan=True)
        assert _sha256_array(got_full) == _sha256_array(expected)
        summary = store.plan_summary()
        assert summary["flat_threads"] == threads
        assert summary["spans_executed"] >= n_files

        # Cropped non-aligned selection.
        got_crop = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("s", 1, 10, 1), ("s", 2, 9, 1), ("s", 3, 13, 1)],
            )
        )
        exp_crop = expected[1:10, 2:9, 3:13]
        assert np.array_equal(got_crop, exp_crop, equal_nan=True)

        # Strided across file boundaries.
        got_stride = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("s", 1, 12, 2), ("s", 0, 10, 3), ("s", 1, 14, 2)],
            )
        )
        exp_stride = expected[1:12:2, 0:10:3, 1:14:2]
        assert np.array_equal(got_stride, exp_stride, equal_nan=True)

        # Reversed concat axis AND reversed non-concat axis.
        got_rev = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("s", None, None, -1), ("s", None, None, -1), ("s", 2, 12, 1)],
            )
        )
        exp_rev = expected[::-1, ::-1, 2:12]
        assert np.array_equal(got_rev, exp_rev, equal_nan=True)
        assert _sha256_array(got_rev) == _sha256_array(exp_rev)

        # Duplicate fancy indices along concat axis (exercises fallback scatter).
        idx_list = [5, 1, 5, 0, 11, 1]
        got_dup = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("a", idx_list), ("s", None, None, 1), ("s", None, None, 1)],
            )
        )
        assert np.array_equal(got_dup, expected[idx_list], equal_nan=True)

        # Scalar drop along concat axis.
        got_scalar = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                file_lens,
                [("i", 7), ("s", None, None, -1), ("s", None, None, 1)],
            )
        )
        assert np.array_equal(got_scalar, expected[7, ::-1, :], equal_nan=True)


def test_mf_concat_sparse_nofill_and_non_leading_axis(tmp_path: pathlib.Path) -> None:
    fill = np.float32(-999.0)
    # Default fill mode: bit-exact match against netCDF4 on every chunk (allocated & sparse).
    paths: list[str] = []
    expected_parts: list[np.ndarray] = []
    for i in range(3):
        p = tmp_path / f"sparse_fill_{i}.nc"
        raw = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8) + float(i * 1000)
        _write_nc4_chunked(
            p,
            raw,
            time_vals=np.arange(i * 4, (i + 1) * 4, dtype=np.float64),
            chunksizes=(1, 3, 4),
            fill_value=float(fill),
            fill_mode=True,
            shuffle=True,
            sparse_only_first=True,
        )
        paths.append(str(p))
        with netCDF4.Dataset(p, "r") as nc:
            nc.set_auto_mask(False)
            expected_parts.append(np.asarray(nc.variables["field"][:], dtype=np.float32))

    expected = np.concatenate(expected_parts, axis=0)
    store = ext.MfNcStore.open(paths, num_threads=2)
    got = np.asarray(
        store.read_concat_slice(
            "field",
            0,
            [4, 4, 4],
            [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
        )
    )
    assert np.array_equal(got, expected, equal_nan=True)
    assert _sha256_array(got) == _sha256_array(expected)

    # NC_NOFILL: netcdf-rust deterministically fills unwritten chunks with declared _FillValue
    # (never leaks uninitialized heap bytes across processes).
    nofill_paths: list[str] = []
    written_first: list[np.ndarray] = []
    for i in range(3):
        p = tmp_path / f"sparse_nofill_{i}.nc"
        raw = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8) + float(i * 1000)
        _write_nc4_chunked(
            p,
            raw,
            time_vals=np.arange(i * 4, (i + 1) * 4, dtype=np.float64),
            chunksizes=(1, 3, 4),
            fill_value=float(fill),
            fill_mode=False,
            shuffle=False,
            sparse_only_first=True,
        )
        nofill_paths.append(str(p))
        written_first.append(raw[:1])
    nf_store = ext.MfNcStore.open(nofill_paths, num_threads=2)
    nf_got = np.asarray(
        nf_store.read_concat_slice(
            "field",
            0,
            [4, 4, 4],
            [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
        )
    )
    for i in range(3):
        base_t = i * 4
        assert np.array_equal(nf_got[base_t : base_t + 1], written_first[i])
        assert np.all(nf_got[base_t + 1 : base_t + 4] == fill)

    # Concat along non-leading axis (axis=1) and trailing axis (axis=2).
    for c_ax in (1, 2):
        sub_paths: list[str] = []
        sub_parts: list[np.ndarray] = []
        shape = [2, 3, 4]
        for i in range(2):
            p = tmp_path / f"axis_{c_ax}_{i}.nc"
            data = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape) + i * 100.0
            _write_nc4_chunked(
                p,
                data,
                time_vals=np.arange(shape[0], dtype=np.float64),
                chunksizes=(1, 2, 2),
                dtype="f8",
            )
            sub_paths.append(str(p))
            sub_parts.append(data)
        exp_ax = np.concatenate(sub_parts, axis=c_ax)
        ax_store = ext.MfNcStore.open(sub_paths, num_threads=2)
        got_ax = np.asarray(
            ax_store.read_concat_slice(
                "field",
                c_ax,
                [shape[c_ax], shape[c_ax]],
                [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, -1)],
            )
        )
        assert np.array_equal(got_ax, exp_ax[:, :, ::-1], equal_nan=True)


def test_mf_classic_and_mixed_storage_parity_with_netcdf4(tmp_path: pathlib.Path) -> None:
    paths: list[str] = []
    parts: list[np.ndarray] = []
    for i in range(3):
        p = tmp_path / f"classic_{i}.nc"
        arr = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5) + float(i * 50)
        with netCDF4.Dataset(p, "w", format="NETCDF3_CLASSIC") as nc:
            nc.createDimension("time", None)
            nc.createDimension("lat", 4)
            nc.createDimension("lon", 5)
            tv = nc.createVariable("time", "f8", ("time",))
            tv.units = "days since 2021-01-01"
            tv[:] = np.arange(i * 2, (i + 1) * 2, dtype=np.float64)
            v = nc.createVariable("field", "f4", ("time", "lat", "lon"))
            v[:] = arr
        paths.append(str(p))
        parts.append(arr)

    expected = np.concatenate(parts, axis=0)
    with netcdfrust.open_mfdataset(paths, combine="by_coords", num_threads=2) as ds:
        got = ds["field"].values
    assert np.array_equal(got, expected, equal_nan=True)
    assert _sha256_array(got) == _sha256_array(expected)


def test_mf_concat_respects_session_num_threads_bound(tmp_path: pathlib.Path) -> None:
    paths: list[str] = []
    for i in range(4):
        p = tmp_path / f"bound_{i}.nc"
        data = np.full((2, 4, 4), float(i), dtype=np.float32)
        _write_nc4_chunked(
            p,
            data,
            time_vals=np.arange(i * 2, (i + 1) * 2, dtype=np.float64),
            chunksizes=(1, 2, 2),
        )
        paths.append(str(p))

    with netcdfrust.PlannedSession(
        max_mem="64 MiB",
        num_threads=1,
        alloc_cpus_override=8,
        available_bytes_override=1024**3,
        total_bytes_override=2 * 1024**3,
        process_rss_bytes_override=32 * 1024**2,
    ) as sess:
        store = ext.MfNcStore.open(paths, session=sess.raw)
        assert store.flat_threads == 1
        assert store.plan_summary()["flat_threads"] == 1
        out = np.asarray(
            store.read_concat_slice(
                "field",
                0,
                [2, 2, 2, 2],
                [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
            )
        )
        assert store.plan_summary()["last_pool_threads"] == 1
        assert out.shape == (8, 4, 4)
        for i in range(4):
            assert np.all(out[i * 2 : (i + 1) * 2] == float(i))

    # Explicit num_threads must not be silently clamped by outer_workers in the flat pool.
    with netcdfrust.PlannedSession(
        max_mem="64 MiB",
        alloc_cpus_override=8,
        physical_cpus_override=8,
        available_bytes_override=1024**3,
        total_bytes_override=2 * 1024**3,
        process_rss_bytes_override=32 * 1024**2,
    ) as sess:
        implicit = ext.MfNcStore.open(paths, outer_workers=4, session=sess.raw)
        assert implicit.flat_threads == 2

        explicit = ext.MfNcStore.open(paths, outer_workers=4, num_threads=8, session=sess.raw)
        assert explicit.flat_threads == 8
        assert explicit.plan_summary()["flat_threads"] == 8
        out = np.asarray(
            explicit.read_concat_slice(
                "field",
                0,
                [2, 2, 2, 2],
                [("s", None, None, 1), ("s", None, None, 1), ("s", None, None, 1)],
            )
        )
        assert explicit.plan_summary()["last_pool_threads"] == 8
        assert out.shape == (8, 4, 4)


def test_mf_leased_nc_file_concurrent_eviction_no_deadlock(tmp_path: pathlib.Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    paths: list[str] = []
    for i in range(5):
        p = tmp_path / f"lease_{i}.nc"
        data = np.full((2, 4, 4), float(i + 1), dtype=np.float32)
        _write_nc4_chunked(
            p,
            data,
            time_vals=np.arange(i * 2, (i + 1) * 2, dtype=np.float64),
            chunksizes=(1, 2, 2),
        )
        paths.append(str(p))

    with netcdfrust.PlannedSession(
        max_mem="64 MiB",
        alloc_cpus_override=8,
        available_bytes_override=1024**3,
        total_bytes_override=2 * 1024**3,
        process_rss_bytes_override=32 * 1024**2,
    ) as sess:
        store = ext.MfNcStore.open(paths, max_open_files=1, num_threads=4, session=sess.raw)

        def worker(tid: int) -> None:
            for it in range(25):
                f_idx = (tid + it) % 5
                t0 = f_idx * 2
                arr = np.asarray(
                    store.read_concat_slice(
                        "field",
                        0,
                        [2, 2, 2, 2, 2],
                        [("s", t0, t0 + 2, 1), ("s", None, None, 1), ("s", None, None, 1)],
                    )
                )
                assert arr.shape == (2, 4, 4)
                assert np.all(arr == float(f_idx + 1))

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(worker, tid) for tid in range(4)]
            for fut in futs:
                fut.result(timeout=30)
