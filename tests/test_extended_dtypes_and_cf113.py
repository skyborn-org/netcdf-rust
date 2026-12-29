"""End-to-end tests for float16/bfloat16/complex64/complex128 write support and CF-1.13 linting."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from netcdfrust import NcFileHandle, lint_cf, to_bytes, to_netcdf
from netcdfrust.write import _extract_encoding


def _f16_bits_to_f32_bits(bits: np.ndarray) -> np.ndarray:
    """Exact bit-preserving IEEE binary16 -> binary32 widening matching hdf5-core."""
    out = np.empty(bits.shape, dtype=np.uint32)
    flat_in = bits.astype(np.uint16, copy=False).ravel()
    flat_out = out.ravel()
    for idx, b_val in enumerate(flat_in):
        b = int(b_val)
        sign = (b & 0x8000) << 16
        exp = (b >> 10) & 0x1F
        mant = b & 0x03FF
        if exp == 0:
            if mant == 0:
                flat_out[idx] = sign
            else:
                m = mant
                e = -14
                while (m & 0x0400) == 0:
                    m <<= 1
                    e -= 1
                m &= 0x03FF
                flat_out[idx] = sign | ((e + 127) << 23) | (m << 13)
        elif exp == 0x1F:
            flat_out[idx] = sign | 0x7F80_0000 | (mant << 13)
        else:
            flat_out[idx] = sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    return out


def _read_var_raw_u32(nc: NcFileHandle, name: str) -> np.ndarray:
    arr = np.asarray(nc.read_variable(name))
    return arr.view(np.uint32)


def test_float16_bfloat16_complex_round_trip_file_and_bytes(tmp_path: Path) -> None:
    f16_bits = np.array(
        [[0x0000, 0x8000, 0x0001, 0x83FF], [0x3C00, 0x7C00, 0xFC00, 0x7E5A]],
        dtype=np.uint16,
    )
    f16_arr = f16_bits.view(np.float16)
    bf16_bits = np.array(
        [[0x0000, 0x8000, 0x0001, 0x807F], [0x3F80, 0x7F80, 0xFF80, 0x7FC9]],
        dtype=np.uint16,
    )
    c64_arr = (
        np.array(
            [
                0x0000_0000,
                0x8000_0000,  # (+0.0, -0.0)
                0x0000_0001,
                0x7F80_0000,  # (min subnormal, +inf)
                0xFF80_0000,
                0x7FC0_1234,  # (-inf, qNaN with payload)
                0x3FC0_0000,
                0xC010_0000,  # (1.5, -2.25)
            ],
            dtype=np.uint32,
        )
        .view(np.complex64)
        .reshape(2, 2)
    )
    c128_arr = (
        np.array(
            [
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0000,  # (-0.0, +0.0)
                0x0000_0000_0000_0001,
                0x7FF0_0000_0000_0000,  # (min subnormal, +inf)
                0xFFF0_0000_0000_0000,
                0x7FF8_0000_0000_ABCD,  # (-inf, qNaN with payload)
                0x400A_0000_0000_0000,
                0xC012_0000_0000_0000,  # (3.25, -4.5)
            ],
            dtype=np.uint64,
        )
        .view(np.complex128)
        .reshape(2, 2)
    )

    dataset: dict[str, Any] = {
        "dims": {"y": 2, "x": 4, "cx": 2},
        "vars": {
            "f16_le": (("y", "x"), f16_arr),
            "f16_be": (("y", "x"), f16_arr.astype(">f2")),
            "bf16_raw": (("y", "x"), bf16_bits),
            "c64": (("y", "cx"), c64_arr),
            "c128": (("y", "cx"), c128_arr),
            "c64_be": (("y", "cx"), c64_arr.astype(">c8")),
        },
    }
    encoding = {
        "f16_le": {
            "chunksizes": (1, 4),
            "zlib": True,
            "complevel": 2,
            "shuffle": True,
            "fletcher32": True,
            "_FillValue": np.uint16(0x7E11).view(np.float16),
        },
        "f16_be": {
            "chunksizes": (1, 4),
            "byte_order": "big",
            "_FillValue": np.uint16(0x7E22).view(np.float16),
        },
        "bf16_raw": {
            "dtype": "bfloat16",
            "chunksizes": (1, 4),
            "zlib": True,
            "shuffle": True,
            "_FillValue": np.uint16(0x7FC7),
        },
        "c64": {
            "chunksizes": (1, 2),
            "zlib": True,
            "shuffle": True,
            "_FillValue": np.complex64(9.5 - 9.5j),
        },
        "c128": {
            "chunksizes": (1, 2),
            "byte_order": "big",
            "_FillValue": np.complex128(12.25 - 12.25j),
        },
        "c64_be": {
            "byte_order": "big",
        },
    }

    out_path = tmp_path / "ext_dtypes.nc"
    to_netcdf(dataset, out_path, encoding=encoding)
    payload = to_bytes(dataset, encoding=encoding)
    stream = io.BytesIO()
    to_netcdf(dataset, stream, encoding=encoding)
    assert len(stream.getvalue()) > 0

    for label, nc in [
        ("file", NcFileHandle.open(str(out_path))),
        ("bytes", NcFileHandle.from_bytes(payload)),
    ]:
        expected_f16 = _f16_bits_to_f32_bits(f16_bits)
        np.testing.assert_array_equal(_read_var_raw_u32(nc, "f16_le"), expected_f16, err_msg=label)
        np.testing.assert_array_equal(_read_var_raw_u32(nc, "f16_be"), expected_f16, err_msg=label)
        expected_bf16 = bf16_bits.astype(np.uint32) << np.uint32(16)
        np.testing.assert_array_equal(_read_var_raw_u32(nc, "bf16_raw"), expected_bf16, err_msg=label)

        got_c64 = np.asarray(nc.read_variable("c64"))
        assert got_c64.dtype == np.complex64
        np.testing.assert_array_equal(got_c64.view(np.uint32), c64_arr.view(np.uint32), err_msg=label)

        got_c64_be = np.asarray(nc.read_variable("c64_be"))
        assert got_c64_be.dtype == np.complex64
        np.testing.assert_array_equal(got_c64_be.view(np.uint32), c64_arr.view(np.uint32), err_msg=label)

        got_c128 = np.asarray(nc.read_variable("c128"))
        assert got_c128.dtype == np.complex128
        np.testing.assert_array_equal(got_c128.view(np.uint64), c128_arr.view(np.uint64), err_msg=label)

    # Verify raw HDF5 descriptors with h5py when available.
    h5py = pytest.importorskip("h5py")
    with h5py.File(out_path, "r") as hf:
        assert hf["f16_le"].dtype == np.dtype("<f2")
        np.testing.assert_array_equal(hf["f16_le"][:].view(np.uint16), f16_bits)
        assert hf["f16_be"].dtype == np.dtype(">f2")
        np.testing.assert_array_equal(hf["f16_be"][:].byteswap().view(np.uint16), f16_bits)
        assert hf["f16_le"].fillvalue.view(np.uint16) == np.uint16(0x7E11)


def test_ml_dtypes_bfloat16_when_installed(tmp_path: Path) -> None:
    ml_dtypes = pytest.importorskip("ml_dtypes")
    raw_bits = np.array([0x0000, 0x8000, 0x0001, 0x3F80, 0x7F80, 0x7FC5], dtype=np.uint16)
    bf_arr = raw_bits.view(ml_dtypes.bfloat16)
    path = tmp_path / "ml_bf16.nc"
    to_netcdf({"dims": {"n": 6}, "vars": {"w": (("n",), bf_arr)}}, path)
    nc_ml = NcFileHandle.open(str(path))
    np.testing.assert_array_equal(_read_var_raw_u32(nc_ml, "w"), raw_bits.astype(np.uint32) << 16)

    # Big-endian bfloat16 scalar _FillValue on uint16 raw bit-view preserves exact LE bits.
    be_bf16 = np.dtype(ml_dtypes.bfloat16).newbyteorder(">")
    be_fill = np.uint16(0x3FC0).view(ml_dtypes.bfloat16).astype(be_bf16)
    enc = _extract_encoding(
        "w",
        {"w": {"dtype": "bfloat16", "_FillValue": be_fill}},
        np.dtype("<u2"),
        np,
    )
    assert enc["fill_value_le"] == np.uint16(0x3FC0).astype("<u2").tobytes()


def test_raw_bit_view_fill_value_and_classic_big_endian_rejection(tmp_path: Path) -> None:
    enc_f16 = _extract_encoding(
        "x",
        {"x": {"dtype": "float16", "_FillValue": np.float16(1.5)}},
        np.dtype("<u2"),
        np,
    )
    assert enc_f16["fill_value_le"] == np.uint16(0x3E00).astype("<u2").tobytes()

    enc_f16_be = _extract_encoding(
        "x",
        {"x": {"dtype": "float16", "_FillValue": np.float16(1.5).astype(">f2")}},
        np.dtype("<u2"),
        np,
    )
    assert enc_f16_be["fill_value_le"] == np.uint16(0x3E00).astype("<u2").tobytes()

    enc_f16_py = _extract_encoding(
        "x",
        {"x": {"dtype": "float16", "_FillValue": 1.5}},
        np.dtype("<u2"),
        np,
    )
    assert enc_f16_py["fill_value_le"] == np.uint16(0x3E00).astype("<u2").tobytes()

    enc_f16_raw = _extract_encoding(
        "x",
        {"x": {"dtype": "float16", "_FillValue": np.uint16(0x7E11)}},
        np.dtype("<u2"),
        np,
    )
    assert enc_f16_raw["fill_value_le"] == np.uint16(0x7E11).astype("<u2").tobytes()

    enc_bf16_py = _extract_encoding(
        "x",
        {"x": {"dtype": "bfloat16", "_FillValue": 1.5}},
        np.dtype("<u2"),
        np,
    )
    assert enc_bf16_py["fill_value_le"] == np.uint16(0x3FC0).astype("<u2").tobytes()

    enc_bf16_f32 = _extract_encoding(
        "x",
        {"x": {"dtype": "bfloat16", "_FillValue": np.float32(-2.25)}},
        np.dtype("<u2"),
        np,
    )
    assert enc_bf16_f32["fill_value_le"] == np.uint16(0xC010).astype("<u2").tobytes()

    # End-to-end uint16 raw bit-view float16 with np.float16(1.5) _FillValue.
    raw_u16 = np.array([0x0000, 0x3C00, 0x3E00, 0x7C00], dtype=np.uint16)
    f16_bytes = to_bytes(
        {"dims": {"n": 4}, "vars": {"x": (("n",), raw_u16)}},
        encoding={"x": {"dtype": "float16", "_FillValue": np.float16(1.5)}},
    )
    nc_f16 = NcFileHandle.from_bytes(f16_bytes)
    np.testing.assert_array_equal(_read_var_raw_u32(nc_f16, "x"), _f16_bits_to_f32_bits(raw_u16))

    # Classic and CDF5 reject explicit big-endian byte_order and Hdf5Complex.
    for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_DATA"):
        with pytest.raises(ValueError, match="NETCDF4"):
            to_bytes(
                {"dims": {"n": 2}, "vars": {"a": (("n",), np.array([1.0, 2.0], dtype=np.float32))}},
                format=fmt,
                encoding={"a": {"byte_order": "big"}},
            )
        with pytest.raises(ValueError, match="NETCDF4"):
            to_netcdf(
                {"dims": {"n": 2}, "vars": {"a": (("n",), np.array([1.0, 2.0], dtype=np.float32))}},
                tmp_path / f"bad_{fmt}.nc",
                format=fmt,
                encoding={"a": {"byte_order": "big"}},
            )
        with pytest.raises(ValueError, match="NETCDF4"):
            to_bytes(
                {"dims": {"n": 2}, "vars": {"z": (("n",), np.array([1 + 2j, 3 + 4j], dtype=np.complex64))}},
                format=fmt,
                encoding={"z": {"complex_storage": "hdf5_complex"}},
            )

    # Big-endian float32/int32 region update round-trips both updated and untouched rows.
    be_path = tmp_path / "be_f4_i4.nc"
    f4_init = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=np.float32)
    i4_init = np.array([[10, -20], [30, -40]], dtype=np.int32)
    to_netcdf(
        {"dims": {"y": 2, "x": 2}, "vars": {"f": (("y", "x"), f4_init), "i": (("y", "x"), i4_init)}},
        be_path,
        encoding={
            "f": {"chunksizes": (1, 2), "byte_order": "big"},
            "i": {"chunksizes": (1, 2), "byte_order": "big"},
        },
    )
    f4_patch = np.array([[9.5, -11.25]], dtype=np.float32)
    i4_patch = np.array([[99, -777]], dtype=np.int32)
    to_netcdf(
        {"dims": {"y": 1, "x": 2}, "vars": {"f": (("y", "x"), f4_patch), "i": (("y", "x"), i4_patch)}},
        be_path,
        mode="a",
        region={"y": slice(1, 2)},
        encoding={"f": {"byte_order": "big"}, "i": {"byte_order": "big"}},
    )
    nc_be = NcFileHandle.open(str(be_path))
    np.testing.assert_array_equal(np.asarray(nc_be.read_variable("f")), np.vstack([f4_init[:1], f4_patch]))
    np.testing.assert_array_equal(np.asarray(nc_be.read_variable("i")), np.vstack([i4_init[:1], i4_patch]))


def test_extended_dtypes_validation_and_append_region(tmp_path: Path) -> None:
    # Reject CF packing on float16 / complex64 / bfloat16.
    with pytest.raises(ValueError, match="CF packing"):
        to_bytes(
            {"dims": {"n": 2}, "vars": {"x": (("n",), np.array([1.0, 2.0], dtype=np.float16))}},
            encoding={"x": {"scale_factor": 0.1, "dtype": "int16"}},
        )
    with pytest.raises(ValueError, match="CF packing"):
        to_bytes(
            {"dims": {"n": 2}, "vars": {"x": (("n",), np.array([1 + 2j, 3 + 4j], dtype=np.complex64))}},
            encoding={"x": {"auto_pack": True, "dtype": "int16"}},
        )
    with pytest.raises(ValueError, match="bfloat16"):
        to_bytes(
            {"dims": {"n": 2}, "vars": {"x": (("n",), np.array([1.0, 2.0], dtype=np.float32))}},
            encoding={"x": {"dtype": "bfloat16"}},
        )
    with pytest.raises(ValueError, match="NETCDF4"):
        to_bytes(
            {"dims": {"n": 2}, "vars": {"x": (("n",), np.array([1.0, 2.0], dtype=np.float16))}},
            format="NETCDF3_CLASSIC",
        )
    with pytest.raises(ValueError, match="unsupported"):
        to_bytes(
            {"dims": {"n": 2}, "vars": {"x": (("n",), np.array([1.0, 2.0], dtype=np.float16))}},
            encoding={"x": {"chunksizes": (2,), "compression": "zfp"}},
        )

    # Region update on compound complex64 and extended float16 + mode="a" add new var.
    path = tmp_path / "append_ext.nc"
    c64 = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=np.complex64)
    to_netcdf(
        {"dims": {"y": 2, "x": 2}, "vars": {"z": (("y", "x"), c64)}},
        path,
        encoding={"z": {"chunksizes": (1, 2)}},
    )
    patch = np.array([[9 + 10j, 11 + 12j]], dtype=np.complex64)
    to_netcdf(
        {"dims": {"y": 1, "x": 2}, "vars": {"z": (("y", "x"), patch)}},
        path,
        mode="a",
        region={"y": slice(1, 2)},
    )
    bf_extra = np.array([[0x3F80, 0x4000], [0xC000, 0x7FC1]], dtype=np.uint16)
    to_netcdf(
        {"dims": {"y": 2, "x": 2}, "vars": {"b": (("y", "x"), bf_extra)}},
        path,
        mode="a",
        encoding={"b": {"dtype": "bfloat16"}},
    )
    nc_app = NcFileHandle.open(str(path))
    got_z = np.asarray(nc_app.read_variable("z"))
    np.testing.assert_array_equal(got_z[0], c64[0])
    np.testing.assert_array_equal(got_z[1], patch[0])
    np.testing.assert_array_equal(_read_var_raw_u32(nc_app, "b"), bf_extra.astype(np.uint32) << 16)

    # Native HDF5 2.0 H5T_COMPLEX storage option round-trips cleanly.
    c128_path = tmp_path / "c128_h5.nc"
    c128 = np.array([1.0 - 2.0j, -3.5 + 4.25j], dtype=np.complex128)
    to_netcdf(
        {"dims": {"n": 2}, "vars": {"z": (("n",), c128)}},
        c128_path,
        encoding={"z": {"complex_storage": "hdf5_complex"}},
    )
    nc_c128 = NcFileHandle.open(str(c128_path))
    got = np.asarray(nc_c128.read_variable("z"))
    assert got.dtype == np.complex128
    np.testing.assert_array_equal(got.view(np.uint64), c128.view(np.uint64))


def test_cf113_lint_conventions_and_utc_tai_timezone_rule(tmp_path: Path) -> None:
    meta_attrs = {
        "Conventions": "CF-1.13",
        "title": "CF-1.13 test",
        "institution": "Test",
        "source": "Synthetic",
        "history": "Created for test",
        "references": "CF-1.13",
        "comment": "Unit test",
    }
    clean_path = tmp_path / "cf113_clean.nc"
    to_netcdf(
        {
            "dims": {"time": 2},
            "attrs": meta_attrs,
            "vars": {
                "time": (
                    ("time",),
                    np.array([0.0, 1.0], dtype=np.float64),
                    {
                        "standard_name": "time",
                        "calendar": "utc",
                        "units": "seconds since 2025-01-01T00:00:00Z",
                    },
                )
            },
        },
        clean_path,
    )
    rep_clean = lint_cf(str(clean_path))
    assert rep_clean.cf_version == "1.13"
    assert rep_clean.error_count == 0, rep_clean.to_text()
    assert rep_clean.warning_count == 0, rep_clean.to_text()

    bad_tz_path = tmp_path / "cf113_bad_tz.nc"
    to_netcdf(
        {
            "dims": {"time": 2},
            "attrs": meta_attrs,
            "vars": {
                "time": (
                    ("time",),
                    np.array([0.0, 1.0], dtype=np.float64),
                    {
                        "standard_name": "time",
                        "calendar": "tai",
                        "units": "seconds since 2025-01-01T00:00:00+02:00",
                    },
                )
            },
        },
        bad_tz_path,
    )
    rep_bad = lint_cf(str(bad_tz_path))
    rule_ids = {d["rule_id"] for d in rep_bad.to_dict()["diagnostics"]}
    assert "CF-TIME-004" in rule_ids, rep_bad.to_text()


def test_bfloat16_fill_value_decodes_as_float_attr(tmp_path: Path) -> None:
    import netcdfrust

    out_path = tmp_path / "bf16_fill.nc"
    data = np.array([0x3F80, 0x4000, 0x3FC0], dtype=np.uint16)
    to_netcdf(
        {"dims": {"n": 3}, "vars": {"x": (("n",), data)}},
        out_path,
        encoding={"x": {"dtype": "bfloat16", "_FillValue": 1.5}},
    )
    with netcdfrust.open(out_path) as ds:
        fill = ds.variables["x"].attrs["_FillValue"]
        assert isinstance(fill, (float, np.floating)), f"unexpected _FillValue type: {type(fill)} ({fill!r})"
        assert float(fill) == pytest.approx(1.5)
    with netcdfrust.Dataset(out_path, "r") as ds_compat:
        compat_fill = ds_compat.variables["x"].getncattr("_FillValue")
        assert isinstance(compat_fill, (float, np.floating))
        assert float(compat_fill) == pytest.approx(1.5)
