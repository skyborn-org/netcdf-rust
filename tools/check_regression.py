#!/usr/bin/env python3
"""Structured bit-exact numerical parity gate for NetCDF read and write paths.

Compares ``netcdfrust`` against reference ``netCDF4`` (``libnetcdf``) across:

* **committed fixtures**: every numeric variable of ``testdata/netcdf4``;
* **synthetic multi-chunk reads**: multi-chunk B-tree v1 hyperslab slices
  (head, middle, tail, strided, reversed, point), ``shuffle + deflate +
  fletcher32``, all integer/float dtypes (including ``i64``/``u64`` beyond
  ``2**53``), unlimited dimensions, nested groups, CF packing
  (``scale_factor``/``add_offset``), explicit ``_FillValue``/``NaN``/``Inf``,
  and CF time coordinates (``standard``, ``noleap``, ``360_day``);
* **reference writer roundtrip**: CDF-1/2/5 and NetCDF-4 files written by
  ``netCDF4`` and read back through ``netcdfrust``;
* **pure-Rust writer dual-readback** (when ``--writer-dir`` is provided):
  CDF-1/2/5, chunked compressed NetCDF-4, ``NC_NOFILL``,
  ``StreamingNetcdfWriter``, and ``Nc4Appender`` files emitted by
  ``netcdf-writer``, verified across ``netcdfrust``, ``netCDF4``, and the
  emitter's ground-truth raw-byte manifest.

Every numeric comparison checks shape, semantic dtype, ``max_abs == 0.0``,
``rmse == 0.0``, exact ``NaN``/``Inf``/fill mask equality, and raw-byte
``SHA-256`` equality. Default tolerances are zero (bit-exact).

Usage::

    python -B tools/check_regression.py --require-oracle
    python -B tools/check_regression.py --require-oracle --writer-dir /path/to/fixtures
    python -B tools/check_regression.py --report out.json
    python -B tools/check_regression.py --input out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE_DIR = ROOT / "testdata" / "netcdf4"
# Fixtures whose reference-library behaviour is known to differ or that use
# features outside the numeric parity contract (mirrors tests/oracle).
EXCLUDED_FIXTURES = frozenset(
    {
        "nc4_descendant_unlimited.nc",
        "nc4_groups.nc",
        "nc4_szip.nc",
        "nc4_user_attribute_values.nc",
        "nc4_user_typed_attributes.nc",
    }
)
WRITE_FORMATS = ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA", "NETCDF4")


def _canonical_bytes(arr: Any) -> bytes:
    """Return deterministic little-endian contiguous bytes for SHA-256 hashing."""
    import numpy as np

    np_arr = np.asarray(arr)
    if np_arr.dtype.kind in {"f", "i", "u", "M", "m"}:
        if np_arr.dtype.byteorder == ">":
            np_arr = np_arr.astype(np_arr.dtype.newbyteorder("<"), copy=True)
        return np.ascontiguousarray(np_arr).tobytes()
    h = hashlib.sha256()
    h.update(str(np_arr.dtype).encode("utf-8"))
    h.update(str(np_arr.shape).encode("utf-8"))
    for item in np_arr.ravel().tolist():
        encoded = repr(item).encode("utf-8")
        h.update(len(encoded).to_bytes(8, "little"))
        h.update(encoded)
    return h.digest()


def _sha256(arr: Any) -> str:
    return hashlib.sha256(_canonical_bytes(arr)).hexdigest()


def _fill_mask(arr: Any, fill_value: Any) -> Any:
    import numpy as np

    if fill_value is None:
        return None
    if arr.dtype.kind == "f":
        fv = float(fill_value)
        if math.isnan(fv):
            return np.isnan(arr)
        return arr == np.asarray(fv, dtype=arr.dtype)
    if arr.dtype.kind in {"i", "u"}:
        return arr == np.asarray(int(fill_value), dtype=arr.dtype)
    return None


def _format_slice(slices: tuple[int | slice, ...]) -> str:
    parts: list[str] = []
    for item in slices:
        if isinstance(item, slice):
            start = "" if item.start is None else str(item.start)
            stop = "" if item.stop is None else str(item.stop)
            if item.step is None or item.step == 1:
                parts.append(f"{start}:{stop}")
            else:
                parts.append(f"{start}:{stop}:{item.step}")
        else:
            parts.append(str(item))
    return "[" + ", ".join(parts) + "]"


def _first_mismatch_detail(got: Any, ref: Any) -> dict[str, Any] | None:
    import numpy as np

    if got.shape != ref.shape or got.size == 0:
        return None
    if got.dtype.kind == "f" and ref.dtype.kind == "f":
        got_nan = np.isnan(got)
        ref_nan = np.isnan(ref)
        got_pos = np.isposinf(got)
        ref_pos = np.isposinf(ref)
        got_neg = np.isneginf(got)
        ref_neg = np.isneginf(ref)
        diff_mask = (
            (got_nan != ref_nan)
            | (got_pos != ref_pos)
            | (got_neg != ref_neg)
            | ((~got_nan & ~ref_nan) & (got != ref))
        )
        if not bool(diff_mask.any()):
            got_raw = np.ascontiguousarray(got.astype(got.dtype.newbyteorder("<"), copy=False)).view(
                f"u{got.dtype.itemsize}"
            )
            ref_raw = np.ascontiguousarray(ref.astype(ref.dtype.newbyteorder("<"), copy=False)).view(
                f"u{ref.dtype.itemsize}"
            )
            diff_mask = got_raw != ref_raw
    elif got.dtype.kind in {"M", "m"} and ref.dtype.kind in {"M", "m"}:
        diff_mask = (np.isnat(got) != np.isnat(ref)) | (got.view(np.int64) != ref.view(np.int64))
    else:
        diff_mask = got != ref

    indices = np.argwhere(diff_mask)
    if indices.size == 0:
        return None
    idx = tuple(int(i) for i in indices[0])
    gv = got[idx]
    rv = ref[idx]
    if got.dtype.kind in {"i", "u"} and ref.dtype.kind in {"i", "u"}:
        abs_diff: Any = abs(int(gv) - int(rv))
        return {"index": list(idx), "got": int(gv), "ref": int(rv), "abs_diff": str(abs_diff)}
    if got.dtype.kind == "f" and ref.dtype.kind == "f":
        gf = float(gv)
        rf = float(rv)
        ad = abs(gf - rf) if (math.isfinite(gf) and math.isfinite(rf)) else math.inf
        return {"index": list(idx), "got": repr(gf), "ref": repr(rf), "abs_diff": repr(ad)}
    return {"index": list(idx), "got": repr(gv), "ref": repr(rv), "abs_diff": "non-numeric"}


def _metrics(
    got: Any,
    ref: Any,
    *,
    fill_value: Any = None,
    check_fill_mask: bool = False,
) -> dict[str, Any]:
    """Return dtype, mask, max_abs, rmse, and SHA-256 parity metrics for two arrays."""
    import numpy as np

    got_arr = np.asarray(got)
    ref_arr = np.asarray(ref)
    if got_arr.shape != ref_arr.shape:
        return {
            "shape_match": False,
            "dtype_match": False,
            "finite": False,
            "nan_mask_match": False,
            "fill_mask_match": False,
            "max_abs": math.inf,
            "rmse": math.inf,
            "sha256_got": _sha256(got_arr),
            "sha256_ref": _sha256(ref_arr),
            "sha256_match": False,
            "count": int(ref_arr.size),
        }

    dtype_match = (
        got_arr.dtype.kind == ref_arr.dtype.kind and got_arr.dtype.itemsize == ref_arr.dtype.itemsize
    )
    sha_got = _sha256(got_arr)
    sha_ref = _sha256(ref_arr)
    sha_match = sha_got == sha_ref

    fill_mask_match = True
    if check_fill_mask and fill_value is not None:
        gm = _fill_mask(got_arr, fill_value)
        rm = _fill_mask(ref_arr, fill_value)
        if gm is not None and rm is not None:
            fill_mask_match = bool(np.array_equal(gm, rm))

    nan_mask_match = True
    pattern_ok = True
    max_abs = 0.0
    rmse = 0.0

    if got_arr.dtype.kind == "f" and ref_arr.dtype.kind == "f":
        got_nan = np.isnan(got_arr)
        ref_nan = np.isnan(ref_arr)
        nan_mask_match = bool(np.array_equal(got_nan, ref_nan))
        posinf_ok = bool(np.array_equal(np.isposinf(got_arr), np.isposinf(ref_arr)))
        neginf_ok = bool(np.array_equal(np.isneginf(got_arr), np.isneginf(ref_arr)))
        pattern_ok = nan_mask_match and posinf_ok and neginf_ok
        both = np.isfinite(got_arr) & np.isfinite(ref_arr)
        if bool(both.any()):
            diff = np.abs(got_arr[both].astype(np.float64) - ref_arr[both].astype(np.float64))
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff * diff)))
    elif got_arr.dtype.kind in {"i", "u"} and ref_arr.dtype.kind in {"i", "u"}:
        if not bool(np.array_equal(got_arr, ref_arr)):
            diffs = [
                abs(int(a) - int(b))
                for a, b in zip(got_arr.ravel().tolist(), ref_arr.ravel().tolist(), strict=True)
            ]
            max_int = max(diffs, default=0)
            max_abs = float(max_int)
            rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs)) if diffs else 0.0
    elif got_arr.dtype.kind in {"M", "m"} and ref_arr.dtype.kind in {"M", "m"}:
        got_nat = np.isnat(got_arr)
        ref_nat = np.isnat(ref_arr)
        nan_mask_match = bool(np.array_equal(got_nat, ref_nat))
        pattern_ok = nan_mask_match
        both = (~got_nat) & (~ref_nat)
        if bool(both.any()):
            diff = np.abs(got_arr.view(np.int64)[both] - ref_arr.view(np.int64)[both])
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))
    elif dtype_match:
        equal = bool(np.array_equal(got_arr, ref_arr))
        if not equal:
            max_abs = math.inf
            rmse = math.inf
    else:
        # Cross-kind comparison fallback (e.g. float vs int mismatch).
        got_f = got_arr.astype(np.float64)
        ref_f = ref_arr.astype(np.float64)
        nan_mask_match = bool(np.array_equal(np.isnan(got_f), np.isnan(ref_f)))
        pattern_ok = bool(np.array_equal(np.isfinite(got_f), np.isfinite(ref_f)))
        both = np.isfinite(got_f) & np.isfinite(ref_f)
        if bool(both.any()):
            diff = np.abs(got_f[both] - ref_f[both])
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff * diff)))

    row: dict[str, Any] = {
        "shape_match": True,
        "dtype_match": dtype_match,
        "dtype_got": str(got_arr.dtype),
        "dtype_ref": str(ref_arr.dtype),
        "finite": pattern_ok,
        "nan_mask_match": nan_mask_match,
        "fill_mask_match": fill_mask_match,
        "max_abs": max_abs,
        "rmse": rmse,
        "sha256_got": sha_got,
        "sha256_ref": sha_ref,
        "sha256_match": sha_match,
        "count": int(got_arr.size),
    }
    if not (dtype_match and pattern_ok and fill_mask_match and sha_match and max_abs == 0.0):
        detail = _first_mismatch_detail(got_arr, ref_arr)
        if detail is not None:
            row["first_mismatch"] = detail
    return row


def _record_row(
    rows: list[dict[str, Any]],
    got: Any,
    ref: Any,
    *,
    case: str,
    variable: str,
    group: str | None = None,
    slice_label: str = "full",
    mode: str = "decoded",
    fill_value: Any = None,
    check_fill_mask: bool = False,
) -> None:
    row = _metrics(got, ref, fill_value=fill_value, check_fill_mask=check_fill_mask)
    row.update(
        {
            "case": case,
            "group": group or "/",
            "variable": str(variable),
            "slice": slice_label,
            "mode": mode,
        }
    )
    rows.append(row)


def _compare_datasets(
    path: pathlib.Path,
    label: str,
    *,
    group: str | None = None,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    slices_by_var: dict[str, list[tuple[int | slice, ...]]] | None = None,
    fill_values: dict[str, Any] | None = None,
    defined_only: dict[str, tuple[slice, ...]] | None = None,
) -> list[dict[str, Any]]:
    import xarray as xr

    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint

    mode = "decoded" if (mask_and_scale and decode_times) else "raw"
    rows: list[dict[str, Any]] = []
    with (
        xr.open_dataset(
            path,
            engine="netcdf4",
            group=group,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
        ) as ref,
        xr.open_dataset(
            path,
            engine=NetcdfRustBackendEntrypoint,
            group=group,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
        ) as got,
    ):
        for name in ref.variables:
            ref_var = ref[name]
            if ref_var.dtype.kind not in {"f", "i", "u", "M", "m"} and not (
                decode_times and ref_var.dtype == object and name == "time"
            ):
                continue
            if name not in got.variables:
                rows.append(
                    {
                        "case": label,
                        "group": group or "/",
                        "variable": str(name),
                        "slice": "full",
                        "mode": mode,
                        "shape_match": False,
                        "dtype_match": False,
                        "finite": False,
                        "nan_mask_match": False,
                        "fill_mask_match": False,
                        "max_abs": math.inf,
                        "rmse": math.inf,
                        "sha256_got": "",
                        "sha256_ref": _sha256(ref_var.values),
                        "sha256_match": False,
                    }
                )
                continue
            fv = (fill_values or {}).get(str(name))
            if fv is None and not mask_and_scale:
                fv = ref_var.attrs.get("_FillValue")
            def_sel = (defined_only or {}).get(str(name))
            if def_sel is not None:
                indexers = dict(zip(ref_var.dims, def_sel, strict=True))
                _record_row(
                    rows,
                    got[name].isel(indexers).values,
                    ref_var.isel(indexers).values,
                    case=label,
                    variable=str(name),
                    group=group,
                    slice_label=_format_slice(def_sel),
                    mode=mode,
                    fill_value=fv,
                    check_fill_mask=not mask_and_scale,
                )
                continue
            _record_row(
                rows,
                got[name].values,
                ref_var.values,
                case=label,
                variable=str(name),
                group=group,
                slice_label="full",
                mode=mode,
                fill_value=fv,
                check_fill_mask=not mask_and_scale,
            )
            for sel in (slices_by_var or {}).get(str(name), []):
                indexers = dict(zip(ref_var.dims, sel, strict=True))
                _record_row(
                    rows,
                    got[name].isel(indexers).values,
                    ref_var.isel(indexers).values,
                    case=label,
                    variable=str(name),
                    group=group,
                    slice_label=_format_slice(sel),
                    mode=mode,
                    fill_value=fv,
                    check_fill_mask=not mask_and_scale,
                )
    return rows


def _to_handle_selections(
    sel: tuple[int | slice, ...], shape: tuple[int, ...]
) -> list[tuple[bool, int, int, int]]:
    out: list[tuple[bool, int, int, int]] = []
    for item, dim_len in zip(sel, shape, strict=True):
        if isinstance(item, slice):
            start, stop, step = item.indices(dim_len)
            if step <= 0:
                raise ValueError("direct read_slice requires positive step")
            out.append((True, start, stop, step))
        else:
            idx = item if item >= 0 else dim_len + item
            out.append((False, idx, 0, 0))
    return out


def _compare_direct_handle(
    path: pathlib.Path,
    label: str,
    var_specs: list[tuple[str | None, str, Any, list[tuple[int | slice, ...]]]],
) -> list[dict[str, Any]]:
    import netCDF4
    import numpy as np

    from netcdfrust import NcFileHandle

    rows: list[dict[str, Any]] = []
    handle = NcFileHandle.open(str(path))
    with netCDF4.Dataset(path, "r") as nc:
        nc.set_auto_maskandscale(False)
        for group_path, name, fill_value, slices in var_specs:
            grp = nc
            if group_path:
                for part in group_path.strip("/").split("/"):
                    grp = grp.groups[part]
            var = grp.variables[name]
            var.set_auto_maskandscale(False)
            ref_full = np.asarray(var[...])
            got_full = np.asarray(handle.read_variable(name, group_path))
            _record_row(
                rows,
                got_full,
                ref_full,
                case=label,
                variable=name,
                group=group_path,
                slice_label="full",
                mode="direct",
                fill_value=fill_value,
                check_fill_mask=fill_value is not None,
            )
            for sel in slices:
                if any(isinstance(s, slice) and (s.step or 1) < 0 for s in sel):
                    continue
                ref_slice = np.asarray(var[sel])
                got_slice = np.asarray(
                    handle.read_slice(name, _to_handle_selections(sel, ref_full.shape), group_path)
                )
                _record_row(
                    rows,
                    got_slice,
                    ref_slice,
                    case=label,
                    variable=name,
                    group=group_path,
                    slice_label=_format_slice(sel),
                    mode="direct",
                    fill_value=fill_value,
                    check_fill_mask=fill_value is not None,
                )
    return rows


def _multichunk_slices(shape: tuple[int, ...]) -> list[tuple[int | slice, ...]]:
    """Return head, middle, tail, strided, reversed, and single-point slices."""
    if len(shape) != 3:
        return []
    t, y, x = shape
    slices: list[tuple[int | slice, ...]] = [
        (slice(0, min(5, t)), slice(0, min(6, y)), slice(0, min(9, x))),
        (slice(t // 4, max(t // 4 + 1, (3 * t) // 4)), slice(1, max(2, y - 1)), slice(2, max(3, x - 2))),
        (slice(max(0, t - 5), t), slice(max(0, y - 4), y), slice(max(0, x - 6), x)),
        (slice(0, t, 3), slice(1, y, 2), slice(0, x, 3)),
        (t // 2, y // 2, x // 2),
    ]
    if t >= 4 and y >= 3 and x >= 3:
        slices.append((slice(t - 2, 0, -2), slice(y - 1, None, -2), slice(x - 1, 0, -3)))
    return slices


def _read_parity_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(FIXTURE_DIR.glob("*.nc")):
        if path.name in EXCLUDED_FIXTURES:
            continue
        rows.extend(_compare_datasets(path, f"read:{path.name}"))
    return rows


def _build_synthetic_multichunk_nc4(path: pathlib.Path) -> dict[str, Any]:
    """Create a deterministic multi-chunk NetCDF-4 file exercising B-tree v1,
    shuffle+deflate+fletcher32, unlimited dims, nested groups, CF packing,
    explicit fill values, NaN/Inf, wide 64-bit integers, and CF calendars."""
    import netCDF4
    import numpy as np

    shape = (24, 20, 28)
    chunks = (3, 5, 7)  # 8 * 4 * 4 = 128 chunks
    total = shape[0] * shape[1] * shape[2]

    f32_data = (260.0 + (np.arange(total, dtype=np.float32) % 251) * 0.125).reshape(shape)
    f32_data[0, 1, 2] = np.float32(np.nan)
    f32_data[11, 9, 14] = np.float32(np.nan)
    f32_data[23, 19, 27] = np.float32(-9999.0)
    f32_data[7, 4, 21] = np.float32(-9999.0)

    f64_data = (1000.0 + np.arange(total, dtype=np.float64) * 0.0625).reshape(shape)
    f64_data[2, 3, 4] = np.nan
    f64_data[10, 11, 12] = np.inf
    f64_data[18, 17, 16] = -np.inf
    f64_data[20, 19, 26] = -1.0e20

    i16_data = (((np.arange(total, dtype=np.int32) * 13) % 4000) - 2000).astype(np.int16).reshape(shape)
    i16_data[1, 2, 3] = np.int16(-32767)
    i16_data[15, 14, 13] = np.int16(-32767)

    i32_data = ((np.arange(total, dtype=np.int32) * 17) - 10000).reshape(shape)
    i32_data[4, 5, 6] = np.int32(-999_999)
    i32_data[22, 18, 25] = np.int32(-999_999)

    packed_data = (((np.arange(total, dtype=np.int32) * 7) % 3000) - 1500).astype(np.int16).reshape(shape)
    packed_data[3, 8, 11] = np.int16(-32767)
    packed_data[19, 12, 24] = np.int16(-32767)

    i64_data = np.array(
        [
            -9_007_199_254_740_995,
            -9_007_199_254_740_993,
            -1,
            0,
            9_007_199_254_740_993,
            9_007_199_254_740_995,
            *(9_007_199_254_740_997 + i * 3 for i in range(shape[2] - 6)),
        ],
        dtype=np.int64,
    )
    u64_data = np.array(
        [
            0,
            1,
            9_007_199_254_740_993,
            9_007_199_254_740_995,
            18_000_000_000_000_000_001,
            np.iinfo(np.uint64).max - 2,
            *(9_007_199_254_740_999 + i * 7 for i in range(shape[2] - 6)),
        ],
        dtype=np.uint64,
    )
    u8_data = np.arange(shape[2], dtype=np.uint8) * np.uint8(9)
    i8_data = (np.arange(shape[2], dtype=np.int16) - 14).astype(np.int8)
    u16_data = np.arange(shape[2], dtype=np.uint16) * np.uint16(2000)
    u32_data = np.arange(shape[2], dtype=np.uint32) * np.uint32(150_000_000)

    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", None)
        nc.createDimension("y", shape[1])
        nc.createDimension("x", shape[2])

        t = nc.createVariable("time", "f8", ("time",), zlib=True, complevel=4, shuffle=True, chunksizes=(4,))
        t.units = "hours since 2024-01-01 00:00:00"
        t.calendar = "standard"

        kwargs: dict[str, Any] = {
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "fletcher32": True,
            "chunksizes": chunks,
        }
        v_f32 = nc.createVariable(
            "f32_chk", "f4", ("time", "y", "x"), fill_value=np.float32(-9999.0), **kwargs
        )
        v_f64 = nc.createVariable(
            "f64_chk", "f8", ("time", "y", "x"), fill_value=np.float64(-1.0e20), **kwargs
        )
        v_i16 = nc.createVariable("i16_chk", "i2", ("time", "y", "x"), fill_value=np.int16(-32767), **kwargs)
        v_i32 = nc.createVariable(
            "i32_chk", "i4", ("time", "y", "x"), fill_value=np.int32(-999_999), **kwargs
        )
        v_packed = nc.createVariable(
            "i16_packed", "i2", ("time", "y", "x"), fill_value=np.int16(-32767), **kwargs
        )
        v_packed.scale_factor = np.float64(0.01)
        v_packed.add_offset = np.float64(273.15)

        for var in (v_f32, v_f64, v_i16, v_i32, v_packed):
            var.set_auto_maskandscale(False)

        # Write in three batches along the unlimited time axis to populate B-tree v1 nodes.
        for start, stop in ((0, 8), (8, 17), (17, 24)):
            t[start:stop] = np.arange(start, stop, dtype=np.float64) * 6.0
            v_f32[start:stop, :, :] = f32_data[start:stop, :, :]
            v_f64[start:stop, :, :] = f64_data[start:stop, :, :]
            v_i16[start:stop, :, :] = i16_data[start:stop, :, :]
            v_i32[start:stop, :, :] = i32_data[start:stop, :, :]
            v_packed[start:stop, :, :] = packed_data[start:stop, :, :]

        for name, dtype_str, arr in (
            ("i8_v", "i1", i8_data),
            ("u8_v", "u1", u8_data),
            ("u16_v", "u2", u16_data),
            ("u32_v", "u4", u32_data),
            ("i64_v", "i8", i64_data),
            ("u64_v", "u8", u64_data),
        ):
            v = nc.createVariable(name, dtype_str, ("x",))
            v.set_auto_maskandscale(False)
            v[:] = arr

        # Nested groups with alternate CF calendars and compressed fields.
        obs = nc.createGroup("obs")
        surf = obs.createGroup("surface")
        surf.createDimension("time", 6)
        surf.createDimension("station", 5)
        st = surf.createVariable("time", "f8", ("time",))
        st.units = "days since 2024-01-01 00:00:00"
        st.calendar = "noleap"
        st[:] = np.array([0.0, 30.0, 58.0, 59.0, 90.0, 364.0], dtype=np.float64)
        stemp = surf.createVariable(
            "temp",
            "f4",
            ("time", "station"),
            zlib=True,
            complevel=4,
            shuffle=True,
            fletcher32=True,
            chunksizes=(3, 5),
            fill_value=np.float32(-9999.0),
        )
        stemp.set_auto_maskandscale(False)
        stemp_vals = (280.0 + np.arange(30, dtype=np.float32) * 0.5).reshape(6, 5)
        stemp_vals[1, 2] = np.float32(np.nan)
        stemp_vals[4, 3] = np.float32(-9999.0)
        stemp[:] = stemp_vals

        upper = obs.createGroup("upper_air")
        upper.createDimension("time", 4)
        ut = upper.createVariable("time", "f8", ("time",))
        ut.units = "days since 2024-01-01 00:00:00"
        ut.calendar = "360_day"
        ut[:] = np.array([0.0, 29.0, 30.0, 359.0], dtype=np.float64)

    return {
        "shape": shape,
        "fill_values": {
            "f32_chk": -9999.0,
            "f64_chk": -1.0e20,
            "i16_chk": -32767,
            "i32_chk": -999_999,
            "i16_packed": -32767,
        },
        "surf_fill_values": {"temp": -9999.0},
    }


def _synthetic_multichunk_parity_rows(workdir: pathlib.Path) -> list[dict[str, Any]]:
    path = workdir / "read_multichunk_nc4.nc"
    meta = _build_synthetic_multichunk_nc4(path)
    slices = _multichunk_slices(meta["shape"])
    chunked_vars = ("f32_chk", "f64_chk", "i16_chk", "i32_chk", "i16_packed")
    slices_by_var = {name: slices for name in chunked_vars}

    rows: list[dict[str, Any]] = []
    rows.extend(
        _compare_datasets(
            path,
            "read:multichunk_nc4",
            mask_and_scale=True,
            decode_times=True,
            slices_by_var=slices_by_var,
            fill_values=meta["fill_values"],
        )
    )
    rows.extend(
        _compare_datasets(
            path,
            "read:multichunk_nc4",
            mask_and_scale=False,
            decode_times=False,
            slices_by_var=slices_by_var,
            fill_values=meta["fill_values"],
        )
    )
    for grp, fvs in (("obs/surface", meta["surf_fill_values"]), ("obs/upper_air", {})):
        rows.extend(
            _compare_datasets(
                path,
                "read:multichunk_nc4",
                group=grp,
                mask_and_scale=True,
                decode_times=True,
                fill_values=fvs,
            )
        )
        rows.extend(
            _compare_datasets(
                path,
                "read:multichunk_nc4",
                group=grp,
                mask_and_scale=False,
                decode_times=False,
                fill_values=fvs,
            )
        )

    direct_specs: list[tuple[str | None, str, Any, list[tuple[int | slice, ...]]]] = [
        (None, name, meta["fill_values"][name], slices) for name in chunked_vars
    ]
    direct_specs.extend(
        (None, name, None, []) for name in ("time", "i8_v", "u8_v", "u16_v", "u32_v", "i64_v", "u64_v")
    )
    direct_specs.append(("obs/surface", "temp", -9999.0, []))
    rows.extend(_compare_direct_handle(path, "read:multichunk_nc4", direct_specs))
    return rows


def _write_parity_rows(workdir: pathlib.Path) -> list[dict[str, Any]]:
    import netCDF4
    import numpy as np

    rng = np.random.default_rng(20240607)
    rows: list[dict[str, Any]] = []
    for fmt in WRITE_FORMATS:
        path = workdir / f"write_{fmt.lower()}.nc"
        with netCDF4.Dataset(path, "w", format=fmt) as nc:
            nc.createDimension("t", None)
            nc.createDimension("y", 7)
            nc.createDimension("x", 5)
            f64 = nc.createVariable("f64", "f8", ("t", "y", "x"))
            f32 = nc.createVariable("f32", "f4", ("t", "y", "x"))
            i32 = nc.createVariable("i32", "i4", ("y", "x"))
            i16 = nc.createVariable("i16", "i2", ("x",))
            for var in (f64, f32, i32, i16):
                var.set_auto_maskandscale(False)
            f64[:] = rng.standard_normal((3, 7, 5))
            f32[:] = rng.standard_normal((3, 7, 5)).astype(np.float32)
            i32[:] = rng.integers(-1000, 1000, size=(7, 5), dtype=np.int32)
            i16[:] = rng.integers(-100, 100, size=5, dtype=np.int16)
        rows.extend(_compare_datasets(path, f"write:{fmt}"))
    return rows


def _writer_dual_readback_rows(writer_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Verify netcdf-writer fixtures via netcdfrust, netCDF4, and emitter ground truth."""
    import netCDF4
    import numpy as np

    from netcdfrust import NcFileHandle

    manifest_path = writer_dir / "writer_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"writer manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for entry in manifest["files"]:
        file_path = writer_dir / entry["path"]
        case = f"writer:{entry['path']}"
        if not file_path.is_file():
            rows.append(
                {
                    "case": case,
                    "group": "/",
                    "variable": "<file>",
                    "slice": "full",
                    "mode": "dual-readback",
                    "shape_match": False,
                    "dtype_match": False,
                    "finite": False,
                    "nan_mask_match": False,
                    "fill_mask_match": False,
                    "max_abs": math.inf,
                    "rmse": math.inf,
                    "sha256_got": "",
                    "sha256_ref": "",
                    "sha256_match": False,
                }
            )
            continue

        handle = NcFileHandle.open(str(file_path))
        by_group: dict[str | None, list[dict[str, Any]]] = {}
        with netCDF4.Dataset(file_path, "r") as nc:
            nc.set_auto_maskandscale(False)
            for spec in entry["variables"]:
                group_path = spec.get("group")
                name = spec["name"]
                by_group.setdefault(group_path, []).append(spec)

                expected = np.frombuffer(
                    bytes.fromhex(spec["raw_le_hex"]),
                    dtype=np.dtype(spec["dtype"]),
                ).reshape(tuple(spec["shape"]))

                grp = nc
                if group_path:
                    for part in group_path.strip("/").split("/"):
                        grp = grp.groups[part]
                var = grp.variables[name]
                var.set_auto_maskandscale(False)
                ref_raw = np.asarray(var[...])
                got_raw = np.asarray(handle.read_variable(name, group_path))
                fv = spec.get("fill_value")
                raw_def = spec.get("defined_slice")
                def_sel = tuple(slice(int(a), int(b)) for a, b in raw_def) if raw_def is not None else None

                _record_row(
                    rows,
                    got_raw,
                    expected,
                    case=f"{case}:rust_vs_truth",
                    variable=name,
                    group=group_path,
                    mode="raw",
                    fill_value=fv,
                    check_fill_mask=fv is not None,
                )
                if def_sel is not None:
                    # NC_NOFILL (H5D_FILL_TIME_NEVER) leaves unwritten chunks indeterminate in
                    # libhdf5/libnetcdf; verify exact parity across the written hyperslab.
                    def_label = _format_slice(def_sel)
                    _record_row(
                        rows,
                        ref_raw[def_sel],
                        expected[def_sel],
                        case=f"{case}:nc4_vs_truth",
                        variable=name,
                        group=group_path,
                        slice_label=def_label,
                        mode="raw",
                        fill_value=fv,
                        check_fill_mask=fv is not None,
                    )
                    _record_row(
                        rows,
                        np.asarray(
                            handle.read_slice(
                                name, _to_handle_selections(def_sel, expected.shape), group_path
                            )
                        ),
                        np.asarray(var[def_sel]),
                        case=f"{case}:rust_vs_nc4",
                        variable=name,
                        group=group_path,
                        slice_label=def_label,
                        mode="direct",
                        fill_value=fv,
                        check_fill_mask=fv is not None,
                    )
                    continue
                _record_row(
                    rows,
                    ref_raw,
                    expected,
                    case=f"{case}:nc4_vs_truth",
                    variable=name,
                    group=group_path,
                    mode="raw",
                    fill_value=fv,
                    check_fill_mask=fv is not None,
                )
                slices = _multichunk_slices(expected.shape) if spec.get("check_slices") else []
                _record_row(
                    rows,
                    got_raw,
                    ref_raw,
                    case=f"{case}:rust_vs_nc4",
                    variable=name,
                    group=group_path,
                    mode="direct",
                    fill_value=fv,
                    check_fill_mask=fv is not None,
                )
                for sel in slices:
                    if any(isinstance(s, slice) and (s.step or 1) < 0 for s in sel):
                        continue
                    _record_row(
                        rows,
                        np.asarray(
                            handle.read_slice(name, _to_handle_selections(sel, expected.shape), group_path)
                        ),
                        np.asarray(var[sel]),
                        case=f"{case}:rust_vs_nc4",
                        variable=name,
                        group=group_path,
                        slice_label=_format_slice(sel),
                        mode="direct",
                        fill_value=fv,
                        check_fill_mask=fv is not None,
                    )

        for group_path, specs in by_group.items():
            fvs = {s["name"]: s["fill_value"] for s in specs if s.get("fill_value") is not None}
            def_only = {
                s["name"]: tuple(slice(int(a), int(b)) for a, b in s["defined_slice"])
                for s in specs
                if s.get("defined_slice") is not None
            }
            s_by_var = {
                s["name"]: _multichunk_slices(tuple(s["shape"])) for s in specs if s.get("check_slices")
            }
            rows.extend(
                _compare_datasets(
                    file_path,
                    f"{case}:xarray",
                    group=group_path,
                    mask_and_scale=True,
                    decode_times=True,
                    slices_by_var=s_by_var,
                    fill_values=fvs,
                    defined_only=def_only,
                )
            )
            rows.extend(
                _compare_datasets(
                    file_path,
                    f"{case}:xarray",
                    group=group_path,
                    mask_and_scale=False,
                    decode_times=False,
                    slices_by_var=s_by_var,
                    fill_values=fvs,
                    defined_only=def_only,
                )
            )
    return rows


def build_report(writer_dir: pathlib.Path | None = None) -> dict[str, Any]:
    rows = _read_parity_rows()
    with tempfile.TemporaryDirectory(prefix="nc_parity_") as tmp:
        tmp_path = pathlib.Path(tmp)
        rows.extend(_synthetic_multichunk_parity_rows(tmp_path))
        rows.extend(_write_parity_rows(tmp_path))
    if writer_dir is not None:
        rows.extend(_writer_dual_readback_rows(writer_dir))
    return {"rows": rows}


def check_report(
    report: dict[str, Any],
    *,
    max_abs_tol: float,
    rmse_tol: float,
    require_finite: bool,
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    rows = report.get("rows", [])
    if not rows:
        failures.append("report contains no rows")

    nan_mask_mismatches = 0
    sha256_mismatches = 0
    worst_max_abs = 0.0

    for row in rows:
        grp = row.get("group", "/")
        slc = row.get("slice", "full")
        mode = row.get("mode", "decoded")
        tag = f"{row.get('case')}::{grp}::{row.get('variable')}{slc if slc.startswith('[') else f'[{slc}]'}({mode})"
        row_failed = False
        if not row.get("shape_match", True):
            failures.append(f"{tag}: shape/variable mismatch")
            sha256_mismatches += 1
            nan_mask_mismatches += 1
            worst_max_abs = math.inf
            continue
        if not row.get("dtype_match", True):
            failures.append(f"{tag}: dtype mismatch got={row.get('dtype_got')} ref={row.get('dtype_ref')}")
            row_failed = True
        if not row.get("nan_mask_match", True):
            nan_mask_mismatches += 1
        if require_finite and not row.get("finite", False):
            failures.append(f"{tag}: non-finite/NaN/Inf mask differs from reference")
            row_failed = True
        if not row.get("fill_mask_match", True):
            failures.append(f"{tag}: fill mask differs from reference")
            row_failed = True
        max_abs = float(row.get("max_abs", math.inf))
        rmse = float(row.get("rmse", math.inf))
        if not math.isfinite(max_abs) or max_abs > worst_max_abs:
            worst_max_abs = max_abs
        if not math.isfinite(max_abs) or max_abs > max_abs_tol:
            failures.append(f"{tag}: max_abs={max_abs:.6g} > {max_abs_tol:.6g}")
            row_failed = True
        if not math.isfinite(rmse) or rmse > rmse_tol:
            failures.append(f"{tag}: rmse={rmse:.6g} > {rmse_tol:.6g}")
            row_failed = True
        if "sha256_match" in row and not row.get("sha256_match", False):
            sha256_mismatches += 1
            failures.append(f"{tag}: sha256 mismatch got={row.get('sha256_got')} ref={row.get('sha256_ref')}")
            row_failed = True
        detail = row.get("first_mismatch")
        if row_failed and detail:
            failures.append(
                f"{tag}: first_mismatch index={detail.get('index')} "
                f"got={detail.get('got')} ref={detail.get('ref')} abs_diff={detail.get('abs_diff')}"
            )

    summary = {
        "rows": len(rows),
        "worst_max_abs": worst_max_abs,
        "nan_mask_mismatches": nan_mask_mismatches,
        "sha256_mismatches": sha256_mismatches,
    }
    return failures, summary


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--input", type=pathlib.Path, help="Gate a previously saved JSON report.")
    parser.add_argument("--report", type=pathlib.Path, help="Write the measured report to this JSON file.")
    parser.add_argument(
        "--writer-dir",
        type=pathlib.Path,
        help="Directory containing netcdf-writer fixtures and writer_manifest.json.",
    )
    parser.add_argument("--max-abs", type=float, default=0.0, help="Max allowed absolute error.")
    parser.add_argument("--rmse", type=float, default=0.0, help="Max allowed RMSE.")
    parser.add_argument("--allow-nonfinite", action="store_true", help="Do not require NaN/Inf parity.")
    parser.add_argument(
        "--require-oracle",
        action="store_true",
        help="Fail instead of skipping when the reference netCDF4 library is unavailable.",
    )
    args = parser.parse_args()

    if args.input is not None:
        report = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            message = "netCDF4 reference library not installed"
            if args.require_oracle:
                print(f"Regression check failed: {message}", file=sys.stderr)
                return 1
            print(f"REGRESSION_SKIPPED: {message}")
            return 0
        report = build_report(writer_dir=args.writer_dir)
        if args.report is not None:
            args.report.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    failures, summary = check_report(
        report,
        max_abs_tol=args.max_abs,
        rmse_tol=args.rmse,
        require_finite=not args.allow_nonfinite,
    )
    if failures:
        print(
            "REGRESSION_FAILED "
            f"rows={summary['rows']} "
            f"worst_max_abs={summary['worst_max_abs']:.6g} "
            f"nan_mask_mismatches={summary['nan_mask_mismatches']} "
            f"sha256_mismatches={summary['sha256_mismatches']}",
            file=sys.stderr,
        )
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(
        "REGRESSION_OK "
        f"rows={summary['rows']} "
        f"worst_max_abs={summary['worst_max_abs']:.6g} "
        f"nan_mask_mismatches={summary['nan_mask_mismatches']} "
        f"sha256_mismatches={summary['sha256_mismatches']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
