"""Performance-path parity, zero-copy payload, and concurrency safety tests."""

from __future__ import annotations

import pathlib
import threading

import numpy as np
import pytest

import netcdfx
from netcdfrust import _netcdfrust_rs as ext
from netcdfrust.write import to_bytes, to_netcdf


def _make_sample_dataset() -> dict[str, object]:
    lat = np.linspace(-45.0, 45.0, 12, dtype=np.float64)
    lon = np.linspace(0.0, 330.0, 16, dtype=np.float64)
    temp = np.arange(12 * 16, dtype=np.float32).reshape(12, 16) * np.float32(0.25) - np.float32(10.0)
    mask = (np.arange(12 * 16, dtype=np.int16).reshape(12, 16) % 7) - 3
    flag = np.arange(16, dtype=np.int8) - np.int8(8)
    chars = np.array([b"A", b"B", b"C", b"D", b"E", b"F", b"G", b"H"], dtype="S1")
    return {
        "dims": {"lat": 12, "lon": 16, "tag": 8},
        "attrs": {"title": "payload-parity"},
        "vars": {
            "lat": (("lat",), lat, {"units": "degrees_north"}),
            "lon": (("lon",), lon, {"units": "degrees_east"}),
            "temp": (("lat", "lon"), temp, {"units": "K"}),
            "mask": (("lat", "lon"), mask, {}),
            "flag": (("lon",), flag, {}),
            "chars": (("tag",), chars, {}),
        },
    }


@pytest.mark.parametrize(
    "fmt",
    ["NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"],
)
def test_pybytes_and_memoryview_roundtrip_all_formats(
    tmp_path: pathlib.Path,
    fmt: str,
) -> None:
    arr = np.linspace(-12.5, 99.75, 48, dtype=np.float64).reshape(6, 8)
    raw_bytes = arr.tobytes(order="C")
    raw_view = memoryview(arr).cast("B")
    raw_mut = bytearray(raw_bytes)
    dims = [("y", 6), ("x", 8)]

    paths = [
        tmp_path / f"from_bytes_{fmt}.nc",
        tmp_path / f"from_view_{fmt}.nc",
        tmp_path / f"from_bytearray_{fmt}.nc",
    ]
    for path, payload in zip(paths, [raw_bytes, raw_view, raw_mut], strict=True):
        ext.write_netcdf_dataset(
            str(path),
            dims,
            [
                {
                    "name": "field",
                    "dims": ["y", "x"],
                    "dtype": "f8",
                    "shape": [6, 8],
                    "data": payload,
                }
            ],
            format=fmt,
        )
        with netcdfx.open(path) as ds:
            got = np.asarray(ds["field"][:], dtype=np.float64)
            np.testing.assert_array_equal(got, arr)

    _, nc_bytes_from_bytes = ext.write_netcdf_bytes(
        dims,
        [{"name": "field", "dims": ["y", "x"], "dtype": "f8", "shape": [6, 8], "data": raw_bytes}],
        format=fmt,
    )
    _, nc_bytes_from_view = ext.write_netcdf_bytes(
        dims,
        [{"name": "field", "dims": ["y", "x"], "dtype": "f8", "shape": [6, 8], "data": raw_view}],
        format=fmt,
    )
    assert nc_bytes_from_bytes == nc_bytes_from_view


def test_inplace_editor_accepts_bytes_and_memoryview(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "inplace.nc"
    base = np.zeros((2, 4), dtype=np.float32)
    to_netcdf(
        {"dims": {"t": 2, "x": 4}, "vars": {"v": (("t", "x"), base)}},
        path,
        format="NETCDF4",
        unlimited_dims=["t"],
    )

    ed = ext.Nc4Editor.open(str(path))
    try:
        patch = np.arange(8, dtype=np.float32).reshape(2, 4) + np.float32(1.5)
        ed.write_region("v", "f4", [0, 0], [2, 4], memoryview(patch).cast("B"))
        w_init = np.ones((2, 4), dtype=np.float32) * np.float32(7.0)
        ed.add_variable("w", ["t", "x"], "f4", raw_le_bytes=memoryview(w_init).cast("B"), chunks=[1, 4])
        extra = np.ones((1, 4), dtype=np.float32) * np.float32(9.0)
        ed.append_along_dim(
            "t", 1, [("v", "f4", extra.tobytes(order="C")), ("w", "f4", extra.tobytes(order="C"))]
        )
    finally:
        ed.close()

    with netcdfx.open(path) as ds:
        got_v = np.asarray(ds["v"][:], dtype=np.float32)
        np.testing.assert_array_equal(got_v[:2], patch)
        np.testing.assert_array_equal(got_v[2], np.full((4,), 9.0, dtype=np.float32))


def test_concurrent_numpy_mutation_during_write_is_safe(tmp_path: pathlib.Path) -> None:
    arr = np.zeros((64, 128), dtype=np.float64)
    view = memoryview(arr).cast("B")
    stop = threading.Event()
    errors: list[BaseException] = []
    start_barrier = threading.Barrier(2)

    def mutator() -> None:
        try:
            start_barrier.wait(timeout=5.0)
            val = 1.0
            while not stop.is_set():
                arr.fill(val)
                val += 1.0
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=mutator, daemon=True)
    t.start()
    try:
        start_barrier.wait(timeout=5.0)
        for idx in range(8):
            out = tmp_path / f"concurrent_{idx}.nc"
            ext.write_netcdf_dataset(
                str(out),
                [("y", 64), ("x", 128)],
                [{"name": "v", "dims": ["y", "x"], "dtype": "f8", "shape": [64, 128], "data": view}],
                format="NETCDF4",
            )
            with netcdfx.open(out) as ds:
                got = np.asarray(ds["v"][:], dtype=np.float64)
                assert got.shape == (64, 128)
                assert np.all(np.isfinite(got))
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert not errors


@pytest.mark.parametrize(
    ("fmt", "encoding"),
    [
        ("NETCDF3_CLASSIC", None),
        ("NETCDF3_64BIT_DATA", None),
        ("NETCDF4", None),
        ("NETCDF4", {"temp": {"chunksizes": (4, 8), "zlib": True, "complevel": 3, "shuffle": True}}),
    ],
)
def test_streaming_slab_write_under_tight_memory_budget(
    tmp_path: pathlib.Path,
    fmt: str,
    encoding: dict[str, dict[str, object]] | None,
) -> None:
    ds_in = _make_sample_dataset()
    ref_path = tmp_path / f"ref_{fmt}.nc"
    slab_path = tmp_path / f"slab_{fmt}.nc"
    to_netcdf(ds_in, ref_path, format=fmt, encoding=encoding, unlimited_dims=["lat"])
    to_netcdf(
        ds_in,
        slab_path,
        format=fmt,
        encoding=encoding,
        unlimited_dims=["lat"],
        max_mem_bytes=256,
    )

    with netcdfx.open(ref_path) as ref, netcdfx.open(slab_path) as slab:
        for name in ("lat", "lon", "temp", "mask", "flag", "chars"):
            np.testing.assert_array_equal(np.asarray(slab[name][:]), np.asarray(ref[name][:]))

    raw_blob = to_bytes(ds_in, format=fmt, encoding=encoding, unlimited_dims=["lat"])
    assert len(raw_blob) > 0


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_CLASSIC"])
@pytest.mark.parametrize("file_count", [6, 35])
def test_concat_handle_cache_parity(tmp_path: pathlib.Path, fmt: str, file_count: int) -> None:
    paths: list[str] = []
    expected_rows: list[np.ndarray] = []
    for idx in range(file_count):
        step = np.full((2, 5), float(idx), dtype=np.float32) + np.arange(10, dtype=np.float32).reshape(
            2, 5
        ) * np.float32(0.1)
        expected_rows.append(step)
        p = tmp_path / f"part_{fmt}_{file_count}_{idx:02d}.nc"
        enc = {"temp": {"chunksizes": (1, 5), "zlib": True, "complevel": 1}} if fmt == "NETCDF4" else None
        to_netcdf(
            {
                "dims": {"time": 2, "x": 5},
                "vars": {
                    "time": (("time",), np.array([idx * 2, idx * 2 + 1], dtype=np.int32)),
                    "temp": (("time", "x"), step),
                },
            },
            p,
            format=fmt,
            encoding=enc,
            unlimited_dims=["time"],
        )
        paths.append(str(p))

    out_path = tmp_path / f"concat_{fmt}_{file_count}.nc"
    netcdfx.concat_netcdf(paths, str(out_path), dim="time", mode="record")

    with netcdfx.open(out_path) as ds:
        got = np.asarray(ds["temp"][:], dtype=np.float32)
        np.testing.assert_array_equal(got, np.concatenate(expected_rows, axis=0))


def test_big_endian_nc4_and_filtered_roundtrip(tmp_path: pathlib.Path) -> None:
    data_f8 = np.linspace(-50.0, 50.0, 96, dtype=np.float64).reshape(8, 12)
    data_i4 = (np.arange(96, dtype=np.int32).reshape(8, 12) - 40) * 3
    path = tmp_path / "endian_and_filters.nc"
    to_netcdf(
        {
            "dims": {"y": 8, "x": 12},
            "vars": {
                "temp_be": (("y", "x"), data_f8),
                "count_be": (("y", "x"), data_i4),
            },
        },
        path,
        format="NETCDF4",
        encoding={
            "temp_be": {
                "byte_order": "big",
                "chunksizes": (4, 6),
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
                "fletcher32": True,
            },
            "count_be": {"byte_order": "big", "chunksizes": (4, 6)},
        },
    )
    with netcdfx.open(path) as ds:
        np.testing.assert_array_equal(np.asarray(ds["temp_be"][:], dtype=np.float64), data_f8)
        np.testing.assert_array_equal(np.asarray(ds["count_be"][:], dtype=np.int32), data_i4)
