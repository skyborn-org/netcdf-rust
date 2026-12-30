"""Matrix tests for the unified to_netcdf / to_bytes write pipeline across all codecs."""

from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr

# (label, encoding_extra, expected_filter_id, dtype_kind)
_ALL_CODECS: list[tuple[str, dict[str, Any], int, str]] = [
    ("deflate", {"compression": "deflate", "complevel": 4}, 1, "f"),
    ("zstd", {"compression": "zstd", "complevel": 3}, 32015, "f"),
    ("blosc", {"compression": "blosc", "blosc_clevel": 5, "blosc_shuffle": 1}, 32001, "f"),
    ("blosc_lz4", {"compression": "blosc_lz4", "complevel": 5, "blosc_shuffle": 2}, 32001, "f"),
    ("blosc2", {"compression": "blosc2", "complevel": 5, "blosc_shuffle": 1}, 32026, "f"),
    ("blosc2_zstd", {"compression": "blosc2_zstd", "complevel": 3, "blosc_shuffle": 1}, 32026, "f"),
    ("lz4", {"compression": "lz4"}, 32004, "f"),
    ("bzip2", {"compression": "bzip2", "complevel": 3}, 307, "f"),
    ("bitshuffle", {"compression": "bitshuffle"}, 32008, "f"),
    ("bitshuffle_lz4", {"compression": "bitshuffle_lz4"}, 32008, "f"),
    ("bitshuffle_zstd", {"compression": "bitshuffle_zstd"}, 32008, "f"),
    ("szip", {"compression": "szip", "szip_pixels_per_block": 16}, 4, "f"),
    ("scaleoffset_int", {"compression": "scaleoffset"}, 6, "i"),
    ("scaleoffset_float", {"compression": "scaleoffset", "complevel": 2}, 6, "f"),
    ("nbit_int", {"compression": "nbit", "complevel": 12}, 5, "i"),
    ("nbit_float", {"compression": "nbit", "complevel": 32}, 5, "f"),
]

_LOSSLESS_PARTIAL_APPEND_CODECS = {
    "deflate",
    "zstd",
    "blosc",
    "blosc_lz4",
    "blosc2",
    "blosc2_zstd",
    "lz4",
    "bzip2",
    "bitshuffle",
    "bitshuffle_lz4",
    "bitshuffle_zstd",
}


def _make_sample(
    shape: tuple[int, ...], dtype_kind: str, *, with_fill: bool = False, nbit_12: bool = False
) -> tuple[np.ndarray, Any]:
    size = int(np.prod(shape))
    if dtype_kind == "i":
        arr = (np.arange(size, dtype=np.int16) % 500 + 10).reshape(shape)
        fill: Any = np.int16(4095 if nbit_12 else -32767)
        if with_fill:
            arr = arr.copy()
            arr.flat[0] = fill
        return arr, fill
    # Keep values cleanly representable for scaleoffset float D-scale (2 digits).
    arr = (np.arange(size, dtype=np.float32) * 0.25 + 10.0).reshape(shape)
    fill = np.float32(-999.0)
    if with_fill:
        arr = arr.copy()
        arr.flat[0] = fill
    return arr, fill


def _assert_roundtrip(got: np.ndarray, expected: np.ndarray, label: str) -> None:
    if label == "scaleoffset_float":
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.006)
    else:
        np.testing.assert_array_equal(got, expected)


def _codec_ids(handle: Any, var_name: str) -> list[int]:
    return [int(f["id"]) for f in handle[var_name].filters()]


@pytest.mark.parametrize("label,codec_enc,expected_id,dtype_kind", _ALL_CODECS)
def test_codec_matrix_bytes_bytesio_fill_and_paging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    label: str,
    codec_enc: dict[str, Any],
    expected_id: int,
    dtype_kind: str,
) -> None:
    def fail_temp(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("temporary disk file must not be created for in-memory writes")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_temp)
    monkeypatch.setattr(tempfile, "mkstemp", fail_temp)

    arr, fill = _make_sample((8, 16), dtype_kind, with_fill=True, nbit_12=(label == "nbit_int"))
    enc = {"v": {**codec_enc, "chunksizes": (4, 16), "_FillValue": fill}}
    payload = {
        "dims": {"time": 8, "x": 16},
        "attrs": {"codec": label},
        "vars": {"v": (("time", "x"), arr, {"units": "K"})},
    }

    raw = ncr.to_bytes(payload, encoding=enc, cloud_optimized=True, file_space_page_size=65536)
    assert raw[:4] == b"\x89HDF"
    assert len(raw) % 65536 == 0

    buf = io.BytesIO()
    stream_rep = ncr.to_netcdf(payload, buf, encoding=enc, cloud_optimized=True, file_space_page_size=65536)
    assert stream_rep["bytes_written"] == len(raw)
    assert buf.getvalue() == raw

    with ncr.open(raw) as ds:
        assert expected_id in _codec_ids(ds, "v"), ds["v"].filters()
        assert ds.attrs["codec"] == label
        assert ds["v"].attrs["units"] == "K"
        assert ds["v"].attrs["_FillValue"] == fill
        _assert_roundtrip(ds["v"][:], arr, label)

    out = tmp_path / f"{label}.nc"
    rep = ncr.to_netcdf(
        payload,
        out,
        encoding=enc,
        file_space_page_size=65536,
        max_mem_bytes=2 * 16 * arr.itemsize,
        atomic=True,
    )
    assert out.stat().st_size % 65536 == 0
    assert rep["windows_written"] >= 2
    assert rep["file_space_page_size"] == 65536
    with ncr.open(out) as ds:
        assert expected_id in _codec_ids(ds, "v")
        _assert_roundtrip(ds["v"][:], arr, label)


@pytest.mark.parametrize("label,codec_enc,expected_id,dtype_kind", _ALL_CODECS)
def test_codec_matrix_cf_packing_and_quantization(
    tmp_path: Path,
    label: str,
    codec_enc: dict[str, Any],
    expected_id: int,
    dtype_kind: str,
) -> None:
    # CF packing targets int16; pair cleanly with every codec.
    # For scaleoffset_float / nbit_float, test quantization path instead of int16 packing.
    floats = (np.linspace(260.0, 310.0, 8 * 16, dtype=np.float32)).reshape(8, 16)
    floats_pack = floats.copy()
    floats_pack[0, 0] = np.nan
    floats[0, 0] = -999.0
    if dtype_kind == "i" or label not in {"scaleoffset_float", "nbit_float"}:
        pack_enc: dict[str, Any] = {
            **codec_enc,
            "chunksizes": (4, 16),
            "dtype": "int16",
            "scale_factor": 0.01,
            "add_offset": 273.0,
            "_FillValue": -32767,
        }
        if label == "scaleoffset_float":
            pack_enc = {**pack_enc, "compression": "scaleoffset"}
            pack_enc.pop("complevel", None)
        elif label == "nbit_int":
            pack_enc["scale_factor"] = 0.02
            pack_enc["add_offset"] = 260.0
            pack_enc["_FillValue"] = 4095
        payload = {"dims": {"time": 8, "x": 16}, "vars": {"t": (("time", "x"), floats_pack)}}
        raw = ncr.to_bytes(payload, encoding={"t": pack_enc})
        with ncr.open(raw) as ds:
            assert expected_id in _codec_ids(ds, "t")
            assert ds["t"].dtype == np.int16
            expected_fill = 4095 if label == "nbit_int" else -32767
            expected_scale = 0.02 if label == "nbit_int" else 0.01
            expected_offset = 260.0 if label == "nbit_int" else 273.0
            assert ds["t"].attrs["_FillValue"] == expected_fill
            packed = ds["t"][:]
            valid = ~np.isnan(floats_pack)
            unpacked = packed.astype(np.float64) * expected_scale + expected_offset
            assert np.all(packed[~valid] == expected_fill)
            np.testing.assert_allclose(unpacked[valid], floats_pack[valid], atol=expected_scale * 0.51)

    if dtype_kind == "f":
        q_payload = {"dims": {"time": 8, "x": 16}, "vars": {"q": (("time", "x"), floats)}}
        q_enc = {
            **codec_enc,
            "chunksizes": (4, 16),
            "_FillValue": np.float32(-999.0),
            "quantize_mode": "BitGroom",
            "significant_digits": 3,
        }
        out = tmp_path / f"quant_{label}.nc"
        ncr.to_netcdf(q_payload, out, encoding={"q": q_enc})
        with ncr.open(out) as ds:
            assert expected_id in _codec_ids(ds, "q")
            assert ds["q"].attrs["_QuantizeBitGroomNumberOfSignificantDigits"] == 3
            got = ds["q"][:]
            assert got[0, 0] == np.float32(-999.0)
            valid = floats != np.float32(-999.0)
            np.testing.assert_allclose(got[valid], floats[valid], rtol=5e-3, atol=0.02)


@pytest.mark.parametrize(
    "qmode,attr_name,prec",
    [
        ("BitGroom", "_QuantizeBitGroomNumberOfSignificantDigits", 3),
        ("BitRound", "_QuantizeBitRoundNumberOfSignificantBits", 10),
        ("GranularBitRound", "_QuantizeGranularBitRoundNumberOfSignificantDigits", 3),
    ],
)
def test_all_quantize_modes_with_cf_container_and_to_bytes_parity(
    tmp_path: Path, qmode: str, attr_name: str, prec: int
) -> None:
    arr = np.linspace(1.0, 100.0, 64, dtype=np.float32).reshape(4, 16)
    arr[0, 1] = np.nan
    arr[0, 2] = np.float32(-999.0)
    payload = {"dims": {"time": 4, "x": 16}, "vars": {"v": (("time", "x"), arr)}}
    enc = {
        "v": {
            "compression": "zstd",
            "chunksizes": (2, 16),
            "_FillValue": np.float32(-999.0),
            "quantize_mode": qmode,
            "significant_digits": prec,
            "quantize_cf_metadata": True,
        }
    }
    raw = ncr.to_bytes(payload, encoding=enc)
    out = tmp_path / f"q_{qmode}.nc"
    ncr.to_netcdf(payload, out, encoding=enc, file_space_page_size=65536)
    with ncr.open(raw) as dm, ncr.open(out) as df:
        for ds in (dm, df):
            assert 32015 in _codec_ids(ds, "v")
            assert ds["v"].attrs[attr_name] == prec
            assert "quantization" in ds["v"].attrs
            cname = str(ds["v"].attrs["quantization"])
            assert cname in ds.variables
            got = ds["v"][:]
            assert np.isnan(got[0, 1])
            assert got[0, 2] == np.float32(-999.0)
        np.testing.assert_array_equal(dm["v"][:], df["v"][:])


@pytest.mark.parametrize("label,codec_enc,expected_id,dtype_kind", _ALL_CODECS)
def test_codec_matrix_append_region_add_var_and_atomic_false(
    tmp_path: Path,
    label: str,
    codec_enc: dict[str, Any],
    expected_id: int,
    dtype_kind: str,
) -> None:
    part1, fill = _make_sample((4, 16), dtype_kind, with_fill=True, nbit_12=(label == "nbit_int"))
    part2, _ = _make_sample((4, 16), dtype_kind, with_fill=False)
    part2 = part2 + np.asarray(50, dtype=part1.dtype)
    patch, _ = _make_sample((2, 16), dtype_kind, with_fill=False)
    patch = patch + np.asarray(120, dtype=part1.dtype)

    out = tmp_path / f"append_{label}.nc"
    enc = {"v": {**codec_enc, "chunksizes": (2, 16), "_FillValue": fill}}
    ncr.to_netcdf(
        {"v": (("time", "x"), part1)},
        out,
        mode="w",
        unlimited_dims=["time"],
        encoding=enc,
        file_space_page_size=65536,
    )
    # Chunk-aligned append_dim across every codec.
    ncr.to_netcdf(
        {"v": (("time", "x"), part2)},
        out,
        mode="a",
        append_dim="time",
    )
    # Non-aligned single-row region update across every codec (expands for szip/nbit/scaleoffset).
    row_patch = patch[:1]
    ncr.to_netcdf(
        {"v": (("time", "x"), row_patch)},
        out,
        mode="a",
        region={"time": slice(1, 2)},
    )
    # Add a brand-new filtered variable to the existing file in mode="a".
    extra, _ = _make_sample((8, 16), dtype_kind, with_fill=False)
    ncr.to_netcdf(
        {"w": (("time", "x"), extra)},
        out,
        mode="a",
        encoding={"w": {**codec_enc, "chunksizes": (2, 16), "_FillValue": fill}},
    )

    expected = np.concatenate([part1, part2], axis=0)
    expected[1:2] = row_patch
    with ncr.open(out) as ds:
        assert expected_id in _codec_ids(ds, "v")
        assert expected_id in _codec_ids(ds, "w")
        _assert_roundtrip(ds["v"][:], expected, label)
        _assert_roundtrip(ds["w"][:], extra, label)

    # Partial-chunk append_dim on codecs supported by Hdf5Appender::reverse_write_filters.
    if label in _LOSSLESS_PARTIAL_APPEND_CODECS:
        p_part = tmp_path / f"partial_app_{label}.nc"
        init3, _ = _make_sample((3, 16), dtype_kind, with_fill=False)
        add3, _ = _make_sample((3, 16), dtype_kind, with_fill=False)
        add3 = add3 + np.asarray(30, dtype=init3.dtype)
        ncr.to_netcdf(
            {"v": (("time", "x"), init3)},
            p_part,
            mode="w",
            unlimited_dims=["time"],
            encoding={"v": {**codec_enc, "chunksizes": (2, 16)}},
        )
        ncr.to_netcdf({"v": (("time", "x"), add3)}, p_part, mode="a", append_dim="time")
        with ncr.open(p_part) as ds:
            assert expected_id in _codec_ids(ds, "v")
            _assert_roundtrip(ds["v"][:], np.concatenate([init3, add3], axis=0), label)

    # atomic=False writes in place (preserving inode on POSIX).
    p_inplace = tmp_path / f"inplace_{label}.nc"
    p_inplace.write_bytes(b"seed")
    orig_ino = os.stat(p_inplace).st_ino
    ncr.to_netcdf(
        {"v": (("time", "x"), part1)},
        p_inplace,
        mode="w",
        encoding={"v": {**codec_enc, "chunksizes": (2, 16)}},
        atomic=False,
    )
    assert os.stat(p_inplace).st_ino == orig_ino
    with ncr.open(p_inplace) as ds:
        assert expected_id in _codec_ids(ds, "v")
        _assert_roundtrip(ds["v"][:], part1, label)


def test_mixed_multi_codec_dataset_and_validation_errors(tmp_path: Path) -> None:
    arr_f = np.arange(64, dtype=np.float32).reshape(4, 16)
    arr_i = np.arange(64, dtype=np.int16).reshape(4, 16)
    payload = {
        "dims": {"time": 4, "x": 16},
        "vars": {
            "time": (("time",), np.arange(4, dtype=np.float64)),
            "v_zstd": (("time", "x"), arr_f),
            "v_blosc2": (("time", "x"), arr_f + 1.0),
            "v_deflate": (("time", "x"), arr_f + 2.0),
            "v_nbit": (("time", "x"), arr_i),
            "scalar_meta": ((), np.int32(42)),
        },
    }
    enc = {
        "v_zstd": {"compression": "zstd", "chunksizes": (2, 16)},
        "v_blosc2": {"compression": "blosc2_zstd", "chunksizes": (2, 16)},
        "v_deflate": {"zlib": True, "complevel": 3, "shuffle": True, "chunksizes": (2, 16)},
        "v_nbit": {"compression": "nbit", "complevel": 10, "chunksizes": (2, 16)},
    }
    out = tmp_path / "mixed.nc"
    ncr.to_netcdf(payload, out, encoding=enc)
    raw = ncr.to_bytes(payload, encoding=enc)
    for src in (out, raw):
        with ncr.open(src) as ds:
            assert 32015 in _codec_ids(ds, "v_zstd")
            assert 32026 in _codec_ids(ds, "v_blosc2")
            assert 1 in _codec_ids(ds, "v_deflate")
            assert 5 in _codec_ids(ds, "v_nbit")
            np.testing.assert_array_equal(ds["v_zstd"][:], arr_f)
            np.testing.assert_array_equal(ds["v_blosc2"][:], arr_f + 1.0)
            np.testing.assert_array_equal(ds["v_deflate"][:], arr_f + 2.0)
            np.testing.assert_array_equal(ds["v_nbit"][:], arr_i)
            assert int(ds["scalar_meta"][()]) == 42

    simple = {"dims": {"x": 16}, "vars": {"a": (("x",), np.arange(16, dtype=np.float32))}}
    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_bytes(simple, format="NETCDF3_CLASSIC", encoding={"a": {"compression": "zstd"}})
    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_bytes(
            simple,
            format="NETCDF3_CLASSIC",
            encoding={"a": {"quantize_mode": "bitgroom", "significant_digits": 3}},
        )
    for bad_comp in ("sz",):
        with pytest.raises(ValueError, match="not supported"):
            ncr.to_bytes(simple, encoding={"a": {"compression": bad_comp, "chunksizes": (8,)}})
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(simple, encoding={"a": {"zlib": True, "compression": "zstd"}})
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(simple, encoding={"a": {"significant_digits": 3, "quantize_digits": 4}})
    with pytest.raises(ValueError, match="without significant_digits"):
        ncr.to_bytes(simple, encoding={"a": {"quantize_mode": "bitgroom"}})
    with pytest.raises(ValueError, match="precision"):
        ncr.to_bytes(simple, encoding={"a": {"compression": "nbit", "complevel": 64}})
    with pytest.raises(ValueError, match="scalar"):
        ncr.to_bytes(
            {"dims": {}, "vars": {"s": ((), np.float32(1.0))}},
            encoding={"s": {"compression": "zstd"}},
        )

    code = (
        "import sys, netcdfrust; "
        "_ = netcdfrust.to_netcdf, netcdfrust.to_bytes; "
        "assert 'numpy' not in sys.modules; "
        "assert 'dask' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_write_disable_fillvalue_false_and_endian_aliases(tmp_path: Path) -> None:
    from netcdfrust.write import _collect_dataset_payload, _extract_encoding

    arr = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)

    # #311-1: _FillValue=False disables fill value and strips stale _FillValue from vattrs
    # in both unpacked and CF-packed branches.
    packed_enc = {
        "v": {
            "dtype": "int16",
            "scale_factor": 0.1,
            "add_offset": 0.0,
            "_FillValue": False,
        }
    }
    extracted_packed = _extract_encoding("v", packed_enc, arr.dtype, np)
    assert extracted_packed["packing"] is not None
    assert extracted_packed["packing"]["fill_value"] is None
    assert extracted_packed["fill_value_le"] is None

    _dims, payload_vars, _gattrs = _collect_dataset_payload(
        {
            "dims": {"x": 4},
            "vars": {"v": (("x",), arr, {"_FillValue": np.float32(-999.0), "units": "K"})},
        },
        packed_enc,
    )
    assert "_FillValue" not in payload_vars[0]["attrs"]

    raw_unpacked = ncr.to_bytes(
        {
            "dims": {"x": 4},
            "vars": {"v": (("x",), arr, {"_FillValue": np.float32(-999.0), "units": "K"})},
        },
        encoding={"v": {"_FillValue": False}},
    )
    with ncr.open(raw_unpacked) as ds:
        assert "_FillValue" not in ds.variables["v"].attrs
        assert ds.variables["v"].attrs["units"] == "K"

    raw_packed = ncr.to_bytes(
        {
            "dims": {"x": 4},
            "vars": {"v": (("x",), arr, {"_FillValue": np.float32(-999.0), "units": "K"})},
        },
        encoding=packed_enc,
    )
    with ncr.open(raw_packed) as ds:
        # Must NOT collapse _FillValue=False into int(False)=0 (which would mask 0.0).
        assert ds.variables["v"].attrs.get("_FillValue") != 0
        assert ds.variables["v"].attrs["units"] == "K"
        assert float(ds.variables["v"].attrs["scale_factor"]) == pytest.approx(0.1)
        np.testing.assert_allclose(ds.variables["v"][:] * 0.1, arr, atol=1e-6)

    # #311-2: byte_order and endian aliases normalize identically and reject conflicts.
    for key, raw_val, expected_endian in (
        ("endian", "big", "big"),
        ("endian", "BE", "big"),
        ("endian", ">", "big"),
        ("endian", "little", "little"),
        ("endian", "le", "little"),
        ("endian", "<", "little"),
        ("byte_order", "be", "big"),
        ("byte_order", "le", "little"),
    ):
        p = tmp_path / f"bo_{key}_{expected_endian}.nc"
        ncr.to_netcdf({"dims": {"x": 4}, "vars": {"v": (("x",), arr)}}, p, encoding={"v": {key: raw_val}})
        with ncr.compat.Dataset(p, "r") as ds:
            assert ds.variables["v"].endian() == expected_endian

    # Native / '=' and agreeing byte_order + endian succeed.
    ncr.to_bytes(
        {"dims": {"x": 4}, "vars": {"a": (("x",), arr), "b": (("x",), arr), "c": (("x",), arr)}},
        encoding={
            "a": {"endian": "native"},
            "b": {"byte_order": "=", "endian": "native"},
            "c": {"byte_order": "big", "endian": ">"},
        },
    )

    # Conflicting byte_order and endian raise ValueError.
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(
            {"dims": {"x": 4}, "vars": {"v": (("x",), arr)}},
            encoding={"v": {"byte_order": "big", "endian": "little"}},
        )
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(
            {"dims": {"x": 4}, "vars": {"v": (("x",), arr)}},
            encoding={"v": {"byte_order": "native", "endian": "big"}},
        )


def test_to_netcdf_xarray_encoding_dtypes_and_classic_append(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    nc4 = pytest.importorskip("netCDF4")

    # 1. Per-variable DataArray.encoding is honored, with explicit encoding= taking precedence.
    p_enc = tmp_path / "da_encoding.nc"
    ds = xr.Dataset(
        {
            "t": ("x", np.array([273.15, np.nan, 275.15], dtype=np.float64)),
            "f": ("x", np.array([1.0, 2.0, 3.0], dtype=np.float64)),
        }
    )
    ds["t"].encoding = {"dtype": "int16", "scale_factor": 0.01, "add_offset": 273.15}
    ds["f"].encoding = {"dtype": "float32", "zlib": True, "complevel": 2}
    ncr.to_netcdf(ds, p_enc, encoding={"f": {"dtype": "float64"}})
    with xr.open_dataset(p_enc, engine="netcdf4") as check:
        assert check["t"].encoding["dtype"] == np.int16
        assert float(check["t"].encoding["scale_factor"]) == pytest.approx(0.01)
        assert float(check["t"].encoding["add_offset"]) == pytest.approx(273.15)
        np.testing.assert_allclose(check["t"].values, [273.15, np.nan, 275.15], atol=0.02, equal_nan=True)
        assert check["f"].encoding["dtype"] == np.float64

    # 2. bool, |S*, <U*, object strings, datetime64, timedelta64 in NETCDF4 and NETCDF3_CLASSIC.
    sample_vars = {
        "flag": ("x", np.array([True, False])),
        "fixed_b": ("x", np.array([b"abc", b"de"])),
        "uni": ("x", np.array(["abc", "de"])),
        "obj": ("x", np.array(["hello", "world"], dtype=object)),
        "dt64": ("x", np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")),
        "td64": ("x", np.array([1, 2], dtype="timedelta64[D]")),
    }
    ds_types = xr.Dataset(sample_vars)
    for fmt in ("NETCDF4", "NETCDF3_CLASSIC"):
        p_fmt = tmp_path / f"types_{fmt}.nc"
        ncr.to_netcdf(ds_types, p_fmt, format=fmt)
        raw_bytes = ncr.to_bytes(ds_types, format=fmt)
        assert len(raw_bytes) > 0
        with xr.open_dataset(p_fmt, engine="netcdf4") as got:
            assert got["flag"].dtype == bool
            np.testing.assert_array_equal(got["flag"].values, [True, False])
            np.testing.assert_array_equal(got["dt64"].values, ds_types["dt64"].values)
            assert [
                x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in got["uni"].values
            ] == ["abc", "de"]
            assert [
                x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in got["obj"].values
            ] == ["hello", "world"]
            assert [bytes(x) for x in got["fixed_b"].values] == [b"abc", b"de"]

    # 3. Classic/CDF-2/CDF-5 mode="a", append_dim="t" works cleanly without HDF5 magic error.
    for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"):
        p_cls = tmp_path / f"append_{fmt}.nc"
        ncr.to_netcdf(
            {"t": (("t",), np.array([0.0, 1.0])), "v": (("t",), np.array([10.0, 20.0]))},
            p_cls,
            format=fmt,
            unlimited_dims=["t"],
        )
        rep = ncr.to_netcdf(
            {"t": (("t",), np.array([2.0, 3.0])), "v": (("t",), np.array([30.0, 40.0]))},
            p_cls,
            mode="a",
            append_dim="t",
        )
        assert rep["appended_dim"] == "t"
        assert rep["appended_count"] == 2
        with nc4.Dataset(p_cls, "r") as check_cls:
            np.testing.assert_array_equal(check_cls["t"][:], [0.0, 1.0, 2.0, 3.0])
            np.testing.assert_array_equal(check_cls["v"][:], [10.0, 20.0, 30.0, 40.0])


def _bare_dim_scale_payload() -> tuple[dict[str, Any], int, int]:
    n_time, spec_high, spec_low = 2, 262_144, 131_072
    row_high = np.repeat(np.arange(512, dtype=np.float32), spec_high // 512)
    row_low = np.repeat(np.arange(256, dtype=np.float32), spec_low // 256)
    arr_high = np.broadcast_to(row_high, (n_time, spec_high)).copy()
    arr_low = np.broadcast_to(row_low, (n_time, spec_low)).copy()
    payload = {
        "dims": {"time": n_time, "spec_high": spec_high, "spec_low": spec_low},
        "vars": {
            "var_high": (("time", "spec_high"), arr_high),
            "var_low": (("time", "spec_low"), arr_low),
        },
    }
    return payload, spec_high, spec_low


def _write_compat_quantize_baseline(
    path: Path, payload: dict[str, Any], spec_high: int, spec_low: int
) -> int:
    with ncr.compat.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("spec_high", spec_high)
        ds.createDimension("spec_low", spec_low)
        for vname, dname, chunk_w in (
            ("var_high", "spec_high", spec_high),
            ("var_low", "spec_low", spec_low),
        ):
            var = ds.createVariable(
                vname,
                "f4",
                ("time", dname),
                zlib=True,
                complevel=5,
                shuffle=True,
                chunksizes=(1, chunk_w),
                quantize_mode="BitRound",
                significant_digits=15,
            )
            var[:] = payload["vars"][vname][1]
    return path.stat().st_size


def _bare_dim_pair_encoding(
    spec_high: int,
    spec_low: int,
    high_enc: dict[str, Any],
    low_enc: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    low_base = high_enc if low_enc is None else low_enc
    return {
        "var_high": {**high_enc, "chunksizes": (1, spec_high)},
        "var_low": {**low_base, "chunksizes": (1, spec_low)},
    }


def _assert_bare_dim_scales_unallocated(
    path_or_bytes: Path | bytes, payload: dict[str, Any], spec_high: int, spec_low: int
) -> None:
    expected_high = payload["vars"]["var_high"][1]
    expected_low = payload["vars"]["var_low"][1]
    if isinstance(path_or_bytes, Path) and importlib.util.find_spec("h5py") is not None:
        import h5py

        with h5py.File(path_or_bytes, "r") as h5:
            for dname in ("spec_high", "spec_low", "time"):
                assert h5[dname].id.get_storage_size() == 0

    with ncr.open(path_or_bytes) as ds:
        assert ds.dimensions["spec_high"].size == spec_high
        assert not ds.dimensions["spec_high"].isunlimited()
        assert ds.dimensions["spec_low"].size == spec_low
        assert not ds.dimensions["spec_low"].isunlimited()
        assert ds.dimensions["time"].size == 2
        assert ds.dimensions["time"].isunlimited()
        np.testing.assert_array_equal(ds["var_high"][:], expected_high)
        np.testing.assert_array_equal(ds["var_low"][:], expected_low)

    if isinstance(path_or_bytes, Path) and importlib.util.find_spec("xarray") is not None:
        import xarray as xr

        with xr.open_dataset(path_or_bytes, engine="netcdf-rust") as xds:
            assert xds.sizes == {"time": 2, "spec_high": spec_high, "spec_low": spec_low}
            np.testing.assert_array_equal(xds["var_high"].values, expected_high)
            np.testing.assert_array_equal(xds["var_low"].values, expected_low)


def test_to_netcdf_quantize_and_non_deflate_bare_dim_scales_unallocated(tmp_path: Path) -> None:
    payload, spec_high, spec_low = _bare_dim_scale_payload()
    compat_size = _write_compat_quantize_baseline(
        tmp_path / "compat_bitround15.nc", payload, spec_high, spec_low
    )
    max_expected_bytes = compat_size + 32_768

    enc_cases = [
        (
            "bitround15",
            {
                "zlib": True,
                "complevel": 5,
                "shuffle": True,
                "quantize_mode": "BitRound",
                "significant_digits": 15,
            },
        ),
        ("zstd3", {"compression": "zstd", "complevel": 3}),
        ("lz4", {"compression": "lz4"}),
    ]

    for label, base_enc in enc_cases:
        out = tmp_path / f"to_netcdf_{label}.nc"
        ncr.to_netcdf(
            payload,
            out,
            encoding=_bare_dim_pair_encoding(spec_high, spec_low, base_enc),
            unlimited_dims=["time"],
        )
        assert out.stat().st_size < max_expected_bytes
        _assert_bare_dim_scales_unallocated(out, payload, spec_high, spec_low)


def test_repack_and_memory_to_netcdf_bare_dim_scales_unallocated(tmp_path: Path) -> None:
    payload, spec_high, spec_low = _bare_dim_scale_payload()
    compat_size = _write_compat_quantize_baseline(
        tmp_path / "compat_bitround15.nc", payload, spec_high, spec_low
    )
    max_expected_bytes = compat_size + 32_768

    quantize_enc = _bare_dim_pair_encoding(
        spec_high,
        spec_low,
        {
            "zlib": True,
            "complevel": 5,
            "shuffle": True,
            "quantize_mode": "BitRound",
            "significant_digits": 15,
        },
    )
    mem_bytes = ncr.to_netcdf(payload, None, encoding=quantize_enc, unlimited_dims=["time"])
    assert isinstance(mem_bytes, bytes)
    assert len(mem_bytes) < max_expected_bytes
    _assert_bare_dim_scales_unallocated(mem_bytes, payload, spec_high, spec_low)

    deflate_enc = _bare_dim_pair_encoding(
        spec_high, spec_low, {"zlib": True, "complevel": 5, "shuffle": True}
    )
    deflate_path = tmp_path / "to_netcdf_deflate.nc"
    ncr.to_netcdf(payload, deflate_path, encoding=deflate_enc, unlimited_dims=["time"])
    assert deflate_path.stat().st_size < max_expected_bytes

    repack_path = tmp_path / "repack_deflate.nc"
    ncr.repack_netcdf(deflate_path, repack_path, deflate_level=5, shuffle=True)
    assert repack_path.stat().st_size < max_expected_bytes
    _assert_bare_dim_scales_unallocated(repack_path, payload, spec_high, spec_low)

    rechunk_path = tmp_path / "rechunk_deflate.nc"
    ncr.repack_netcdf(
        deflate_path,
        rechunk_path,
        variable_chunks={"var_high": (2, spec_high), "var_low": (2, spec_low)},
        deflate_level=5,
        shuffle=True,
    )
    assert rechunk_path.stat().st_size < max_expected_bytes
    _assert_bare_dim_scales_unallocated(rechunk_path, payload, spec_high, spec_low)


def test_extended_dtypes_and_nc_string_bare_dim_scales_unallocated(tmp_path: Path) -> None:
    n_time, spec_high = 2, 262_144
    row_f16 = np.repeat(np.arange(512, dtype=np.float16), spec_high // 512)
    arr_f16 = np.broadcast_to(row_f16, (n_time, spec_high)).copy()
    arr_c64 = arr_f16.astype(np.float32).astype(np.complex64)
    arr_f32 = arr_f16.astype(np.float32)

    cases: list[tuple[str, dict[str, Any], dict[str, Any], str | None]] = [
        (
            "ext_f16.nc",
            {
                "dims": {"time": n_time, "spec_high": spec_high},
                "vars": {"v": (("time", "spec_high"), arr_f16)},
            },
            {"v": {"zlib": True, "complevel": 5, "chunksizes": (1, spec_high)}},
            None,
        ),
        (
            "ext_c64.nc",
            {
                "dims": {"time": n_time, "spec_high": spec_high},
                "vars": {"v": (("time", "spec_high"), arr_c64)},
            },
            {
                "v": {
                    "zlib": True,
                    "complevel": 5,
                    "chunksizes": (1, spec_high),
                    "complex_storage": "hdf5_complex",
                }
            },
            None,
        ),
        (
            "nc_string_bare_scale.nc",
            {
                "dims": {"time": n_time, "spec_high": spec_high},
                "vars": {
                    "v": (("time", "spec_high"), arr_f32),
                    "lbl": (("time",), np.array(["alpha", "beta"], dtype=object)),
                },
            },
            {"v": {"zlib": True, "complevel": 5, "chunksizes": (1, spec_high)}},
            "lbl",
        ),
    ]
    for fname, data_payload, enc, str_var in cases:
        out = tmp_path / fname
        ncr.to_netcdf(data_payload, out, encoding=enc, unlimited_dims=["time"])
        assert out.stat().st_size < 65_536
        with ncr.open(out) as ds:
            assert ds.dimensions["spec_high"].size == spec_high
            np.testing.assert_array_equal(ds["v"][:], data_payload["vars"]["v"][1])
            if str_var is not None:
                assert list(ds[str_var][:]) == ["alpha", "beta"]


@pytest.mark.parametrize(
    "label,base_enc",
    [
        ("blosc", {"compression": "blosc", "complevel": 5}),
        ("blosc2", {"compression": "blosc2", "complevel": 5}),
        ("bitshuffle_zstd", {"compression": "bitshuffle_zstd", "complevel": 4}),
        ("bzip2", {"compression": "bzip2", "complevel": 3}),
        ("lzf", {"compression": "lzf"}),
        ("fletcher32", {"zlib": True, "complevel": 5, "fletcher32": True}),
    ],
)
def test_bare_dim_scales_unallocated_across_codecs(
    tmp_path: Path, label: str, base_enc: dict[str, Any]
) -> None:
    payload, spec_high, spec_low = _bare_dim_scale_payload()
    out = tmp_path / f"codec_{label}.nc"
    ncr.to_netcdf(
        payload,
        out,
        encoding=_bare_dim_pair_encoding(spec_high, spec_low, base_enc),
        unlimited_dims=["time"],
    )
    assert out.stat().st_size < 256 * 1024
    _assert_bare_dim_scales_unallocated(out, payload, spec_high, spec_low)


def test_least_significant_digit_and_default_quantize_attrs(tmp_path: Path) -> None:
    payload, spec_high, spec_low = _bare_dim_scale_payload()
    compat_size = _write_compat_quantize_baseline(
        tmp_path / "compat_bitround15.nc", payload, spec_high, spec_low
    )
    p_lsd = tmp_path / "lsd_default_attrs.nc"
    lsd_enc = _bare_dim_pair_encoding(
        spec_high,
        spec_low,
        {
            "zlib": True,
            "complevel": 5,
            "shuffle": True,
            "quantize_mode": "BitRound",
            "least_significant_digit": 15,
        },
    )
    ncr.to_netcdf(payload, p_lsd, encoding=lsd_enc, unlimited_dims=["time"])
    assert p_lsd.stat().st_size < compat_size + 32_768
    with ncr.open(p_lsd) as ds:
        assert ds["var_high"].attrs["_QuantizeBitRoundNumberOfSignificantBits"] == 15
        assert "quantization" not in ds["var_high"].attrs
    _assert_bare_dim_scales_unallocated(p_lsd, payload, spec_high, spec_low)

    tiny_payload = {"dims": {"x": 8}, "vars": {"v": (("x",), np.arange(8, dtype=np.float32))}}
    with pytest.raises(ValueError, match="conflicting precision aliases"):
        ncr.to_bytes(tiny_payload, encoding={"v": {"significant_digits": 5, "least_significant_digit": 3}})
    for key in ("significant_digits", "quantize_digits", "least_significant_digit"):
        for bad_val in (True, 2.5, -1, 256):
            with pytest.raises(ValueError, match="0..=255"):
                ncr.to_bytes(tiny_payload, encoding={"v": {key: bad_val}})


@pytest.mark.parametrize("lvl", [1, 12])
def test_bitshuffle_zstd_complevel_parity(tmp_path: Path, lvl: int) -> None:
    arr = (np.arange(1024, dtype=np.float32) * 0.125).reshape(4, 256)
    payload = {"dims": {"y": 4, "x": 256}, "vars": {"v": (("y", "x"), arr)}}
    p_to = tmp_path / f"bs_zstd_to_{lvl}.nc"
    ncr.to_netcdf(
        payload,
        p_to,
        encoding={"v": {"compression": "bitshuffle_zstd", "complevel": lvl, "chunksizes": (2, 256)}},
    )
    p_cmp = tmp_path / f"bs_zstd_cmp_{lvl}.nc"
    with ncr.compat.Dataset(p_cmp, "w") as ds:
        ds.createDimension("y", 4)
        ds.createDimension("x", 256)
        v = ds.createVariable(
            "v", "f4", ("y", "x"), compression="bitshuffle_zstd", complevel=lvl, chunksizes=(2, 256)
        )
        v[:] = arr

    for path in (p_to, p_cmp):
        with ncr.open(path) as ds:
            flts = ds["v"].filters()
            assert len(flts) == 1
            assert flts[0]["id"] == 32008
            assert flts[0]["client_data"][4] == 3
            assert flts[0]["client_data"][5] == lvl
            np.testing.assert_array_equal(ds["v"][:], arr)


@pytest.mark.parametrize("shuf_flag,expected_code", [(False, 0), (np.bool_(False), 0), (None, 1)])
def test_blosc_shuffle_false_parity(tmp_path: Path, shuf_flag: Any, expected_code: int) -> None:
    arr = (np.arange(1024, dtype=np.float32) * 0.125).reshape(4, 256)
    payload = {"dims": {"y": 4, "x": 256}, "vars": {"v": (("y", "x"), arr)}}
    enc_v: dict[str, Any] = {"compression": "blosc_zstd", "complevel": 4, "chunksizes": (2, 256)}
    if shuf_flag is not None:
        enc_v["shuffle"] = shuf_flag
    p_to = tmp_path / f"blosc_shuf_{expected_code}_{type(shuf_flag).__name__}.nc"
    ncr.to_netcdf(payload, p_to, encoding={"v": enc_v})
    paths = [p_to]
    if shuf_flag is not None:
        p_cmp = tmp_path / f"blosc_cmp_{expected_code}_{type(shuf_flag).__name__}.nc"
        with ncr.compat.Dataset(p_cmp, "w") as ds:
            ds.createDimension("y", 4)
            ds.createDimension("x", 256)
            v = ds.createVariable(
                "v",
                "f4",
                ("y", "x"),
                compression="blosc_zstd",
                complevel=4,
                shuffle=shuf_flag,
                chunksizes=(2, 256),
            )
            v[:] = arr
        paths.append(p_cmp)

    for path in paths:
        with ncr.open(path) as ds:
            flts = ds["v"].filters()
            assert flts[0]["id"] == 32001
            assert flts[0]["client_data"][5] == expected_code
            np.testing.assert_array_equal(ds["v"][:], arr)


def test_netcdf_rust_filters_normalization_and_validation() -> None:
    arr = np.linspace(1.0, 50.0, 256, dtype=np.float32).reshape(4, 64)
    payload = {"dims": {"y": 4, "x": 64}, "vars": {"v": (("y", "x"), arr)}}

    raw_lz4 = ncr.to_bytes(
        payload,
        encoding={
            "v": {
                "chunksizes": (2, 64),
                "zlib": False,
                "complevel": 0,
                "shuffle": False,
                "fletcher32": False,
                "netcdf_rust_filters": [{"id": 32004, "name": "lz4", "client_data": []}],
            }
        },
    )
    with ncr.open(raw_lz4) as ds:
        assert _codec_ids(ds, "v") == [32004]
        np.testing.assert_array_equal(ds["v"][:], arr)

    raw_bs = ncr.to_bytes(
        payload,
        encoding={
            "v": {
                "chunksizes": (2, 64),
                "complevel": 0,
                "netcdf_rust_filters": [
                    {"id": 32008, "name": "bitshuffle", "client_data": [0, 0, 4, 0, 3, 11]}
                ],
            }
        },
    )
    with ncr.open(raw_bs) as ds:
        flts = ds["v"].filters()
        assert [int(f["id"]) for f in flts] == [32008]
        assert flts[0]["client_data"][5] == 11
        np.testing.assert_array_equal(ds["v"][:], arr)

    raw_pipe = ncr.to_bytes(
        payload,
        encoding={
            "v": {
                "chunksizes": (2, 64),
                "netcdf_rust_filters": [{"id": 2}, {"id": 1, "client_data": [5]}, {"id": 3}],
            }
        },
    )
    with ncr.open(raw_pipe) as ds:
        assert _codec_ids(ds, "v") == [2, 1, 3]
        assert ds["v"].filters()[1]["client_data"] == [5]
        np.testing.assert_array_equal(ds["v"][:], arr)

    raw_noshuf = ncr.to_bytes(
        payload,
        encoding={
            "v": {
                "chunksizes": (2, 64),
                "shuffle": False,
                "netcdf_rust_filters": [{"id": 2}, {"id": 1, "client_data": [5]}],
            }
        },
    )
    with ncr.open(raw_noshuf) as ds:
        assert _codec_ids(ds, "v") == [1]

    invalid_filter_cases: list[tuple[Any, str]] = [
        (["not_a_dict"], "mappings"),
        ([{"id": True, "client_data": []}], "integer"),
        ([{"id": 32004, "client_data": "bad"}], "sequence of uint32"),
        ([{"id": 32004, "client_data": [True]}], "integers"),
        ([{"id": 32004, "client_data": [-1]}], "uint32 range"),
        ([{"id": 32004, "client_data": [0x1_0000_0000]}], "uint32 range"),
        ([{"id": 1, "client_data": [10]}], "0..=9"),
        ([{"id": 307, "client_data": [0]}], "1..=9"),
        ([{"id": 4, "client_data": [40, 0]}], "pixels_per_block"),
        ([{"id": 32001, "client_data": [2, 1, 4, 0, 10, 1, 5]}], "0..=9"),
        ([{"id": 32015, "client_data": [0]}], ">= 1"),
        ([{"id": 32004, "client_data": []}, {"id": 32015, "client_data": [3]}], "multiple compression"),
        ([{"id": 32011, "client_data": []}], "unsupported HDF5 filter id"),
        ([{"id": 99999, "client_data": []}], "unsupported HDF5 filter id"),
    ]
    for bad_filters, pattern in invalid_filter_cases:
        with pytest.raises(ValueError, match=pattern):
            ncr.to_bytes(
                payload,
                encoding={"v": {"chunksizes": (2, 64), "netcdf_rust_filters": bad_filters}},
            )

    for extra_enc in (
        {"compression": "zstd", "netcdf_rust_filters": [{"id": 32004, "client_data": []}]},
        {"fletcher32": False, "netcdf_rust_filters": [{"id": 3, "client_data": []}]},
    ):
        with pytest.raises(ValueError, match="conflicting"):
            ncr.to_bytes(payload, encoding={"v": {"chunksizes": (2, 64), **extra_enc}})
