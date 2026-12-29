#!/usr/bin/env python3
"""Validate netcdf-writer/hdf5-writer output against the reference C libraries.

Usage: validate_writer_files.py <dir>

<dir> must contain a manifest.json describing every file the Rust writers
produced, plus the files themselves. Each file is opened with netCDF4-python
(kind "netcdf") or h5py (kind "hdf5") -- both backed by the canonical C
libraries -- and every dimension, variable/dataset, attribute, filter, layout,
fill mode, UDT payload, superblock EOF address, and dimension-scale attachment
listed in the manifest is verified. Optional CLI tools (ncdump, h5dump, h5ls,
h5stat) and xarray are invoked when available and skipped gracefully when
absent; non-zero exits fail hard.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
failures: list[str] = []


def fail(path, what, expected, actual):
    failures.append(f"{path}: {what}\n    expected: {expected!r}\n    actual:   {actual!r}")


def _run_cli_tool(path, args, *, check_stderr=False):
    exe = shutil.which(args[0])
    if exe is None:
        return None
    proc = subprocess.run([exe, *args[1:]], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        fail(
            path,
            f"{args[0]} exited with {proc.returncode}",
            0,
            f"stdout={proc.stdout.strip()!r} stderr={proc.stderr.strip()!r}",
        )
        return None
    if check_stderr and proc.stderr.strip():
        fail(path, f"{args[0]} emitted stderr", "", proc.stderr.strip())
    return proc.stdout


def _read_hdf5_eof_address(path: Path) -> int | None:
    raw = path.read_bytes()
    if len(raw) < 48 or raw[:8] != HDF5_MAGIC:
        return None
    ver = raw[8]
    if ver in (0, 1):
        off_sz = raw[13]
        len_sz = raw[14]
        base_pos = 24
        eof_pos = base_pos + off_sz * 2
        if off_sz == 8 and eof_pos + 8 <= len(raw) and len_sz in (4, 8):
            return int(struct.unpack_from("<Q", raw, eof_pos)[0])
        if off_sz == 4 and eof_pos + 4 <= len(raw):
            return int(struct.unpack_from("<I", raw, eof_pos)[0])
    elif ver in (2, 3):
        off_sz = raw[9]
        eof_pos = 12 + off_sz * 2
        if off_sz == 8 and eof_pos + 8 <= len(raw):
            return int(struct.unpack_from("<Q", raw, eof_pos)[0])
        if off_sz == 4 and eof_pos + 4 <= len(raw):
            return int(struct.unpack_from("<I", raw, eof_pos)[0])
    return None


def _check_hdf5_eof(path: Path, entry: dict) -> None:
    if entry.get("check_eof") is False:
        return
    eof = _read_hdf5_eof_address(path)
    if eof is None:
        return
    size = os.path.getsize(path)
    if size != eof:
        fail(path, "file size != superblock.eof_address", eof, size)


def normalize_attr(value):
    """Normalize an attribute value read by netCDF4/h5py for comparison."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("S", "U", "O"):
            return [normalize_attr(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def attrs_equal(expected, actual):
    actual = normalize_attr(actual)
    if isinstance(expected, list):
        if not isinstance(actual, list):
            actual = [actual]
        if len(expected) != len(actual):
            return False
        return all(attrs_equal(e, a) for e, a in zip(expected, actual))
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(actual, (int, float)):
            return False
        e = np.float64(expected)
        a = np.float64(actual)
        if np.isnan(e) and np.isnan(a):
            return True
        return e == a or np.float32(e) == np.float32(a)
    return expected == actual


def check_attributes(path, owner, expected_attrs, read_attr):
    for name, expected in expected_attrs.items():
        try:
            actual = read_attr(name)
        except (KeyError, AttributeError):
            fail(path, f"{owner}: missing attribute {name!r}", expected, "<absent>")
            continue
        if not attrs_equal(expected, actual):
            fail(path, f"{owner}: attribute {name!r} mismatch", expected, normalize_attr(actual))


def _compare_float_arrays(path, owner, expected, actual, spec):
    rtol = float(spec.get("rtol", 0.0))
    atol = float(spec.get("atol", 0.0))
    if expected.shape != actual.shape:
        fail(path, f"{owner}: shape mismatch", expected.shape, actual.shape)
        return
    if rtol == 0.0 and atol == 0.0:
        if not np.array_equal(expected, actual, equal_nan=True):
            fail(path, f"{owner}: data mismatch", expected.tolist(), actual.tolist())
    elif not np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True):
        fail(path, f"{owner}: data mismatch (rtol={rtol}, atol={atol})", expected.tolist(), actual.tolist())


def check_values(path, owner, spec, data):
    """Compare dataset/variable payload against the manifest spec."""
    if "values" in spec:
        actual = np.asarray(data)
        if actual.dtype.kind == "S":
            fail(path, f"{owner}: expected numeric data, got bytes", spec["values"], actual)
            return
        actual = actual.ravel()
        if actual.dtype.kind in ("i", "u"):
            actual_list = [int(v) for v in actual.tolist()]
            expected_list = [int(v) for v in spec["values"]]
            if expected_list != actual_list:
                fail(path, f"{owner}: data mismatch", expected_list, actual_list)
        elif actual.dtype.kind == "f":
            expected = np.asarray(spec["values"], dtype=actual.dtype).ravel()
            _compare_float_arrays(path, owner, expected, actual, spec)
        else:
            expected = np.asarray(spec["values"], dtype=actual.dtype).ravel()
            if expected.shape != actual.shape or not np.array_equal(expected, actual):
                fail(path, f"{owner}: data mismatch", expected.tolist(), actual.tolist())
    elif "strings" in spec:
        actual = [
            v.decode("utf-8") if isinstance(v, bytes) else str(v)
            for v in np.asarray(data, dtype=object).ravel()
        ]
        if actual != spec["strings"]:
            fail(path, f"{owner}: string data mismatch", spec["strings"], actual)
    elif "char_strings" in spec:
        import netCDF4

        joined = netCDF4.chartostring(np.asarray(data))
        actual = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.atleast_1d(joined)]
        expected = spec["char_strings"]
        if [a.rstrip("\x00") for a in actual] != [e.rstrip("\x00") for e in expected]:
            fail(path, f"{owner}: char data mismatch", expected, actual)
    elif "vlen" in spec:
        actual = [np.asarray(v).tolist() for v in np.asarray(data, dtype=object).ravel()]
        if actual != spec["vlen"]:
            fail(path, f"{owner}: vlen data mismatch", spec["vlen"], actual)
    elif "opaque_hex" in spec:
        actual = [bytes(v).hex() for v in np.asarray(data, dtype=object).ravel()]
        expected = [s.lower() for s in spec["opaque_hex"]]
        if actual != expected:
            fail(path, f"{owner}: opaque payload mismatch", expected, actual)
    elif "compound_rows" in spec:
        arr = np.asarray(data).ravel()
        expected_rows = spec["compound_rows"]
        if len(arr) != len(expected_rows):
            fail(path, f"{owner}: compound row count", len(expected_rows), len(arr))
            return
        for idx, (row, exp) in enumerate(zip(arr, expected_rows)):
            for field, exp_val in exp.items():
                got_val = normalize_attr(row[field])
                if not attrs_equal(exp_val, got_val):
                    fail(path, f"{owner}[{idx}].{field}", exp_val, got_val)
    elif "array_values" in spec:
        actual = np.asarray(data)
        expected = np.asarray(spec["array_values"], dtype=actual.dtype)
        if actual.dtype.kind == "f":
            _compare_float_arrays(path, owner, expected, actual, spec)
        elif not np.array_equal(expected, actual):
            fail(path, f"{owner}: array data mismatch", expected.tolist(), actual.tolist())


def resolve_nc_group(ds, name):
    parts = name.split("/")
    group = ds
    for part in parts[:-1]:
        group = group.groups[part]
    return group, parts[-1]


def _check_xarray_roundtrip(path: Path, entry: dict) -> None:
    if not entry.get("xarray_check"):
        return
    try:
        import xarray as xr
    except ImportError:
        return
    group = entry.get("xarray_group")
    with xr.open_dataset(path, engine="netcdf4", group=group) as ds:
        for spec in entry.get("variables", []):
            leaf = spec["name"].split("/")[-1]
            if group is None and "/" in spec["name"]:
                continue
            if leaf not in ds.variables:
                fail(path, f"xarray missing variable {leaf!r}", leaf, "<absent>")
                continue
            if "shape" in spec and list(ds[leaf].shape) != spec["shape"]:
                fail(path, f"xarray variable {leaf!r} shape", spec["shape"], list(ds[leaf].shape))


def validate_netcdf(path: Path, entry: dict) -> None:
    import netCDF4

    _check_hdf5_eof(path, entry)

    if entry.get("cli_checks", True):
        if entry.get("data_model", "").startswith("NETCDF4"):
            ncdump_out = _run_cli_tool(path, ["ncdump", "-s", "-h", str(path)])
            _run_cli_tool(path, ["h5dump", "-p", "-H", str(path)])
        else:
            ncdump_out = _run_cli_tool(path, ["ncdump", "-h", str(path)])
        if ncdump_out is not None:
            for token in entry.get("ncdump_contains", []):
                if token not in ncdump_out:
                    fail(path, f"ncdump output missing {token!r}", token, ncdump_out[:400])

    ds = netCDF4.Dataset(path, "r")
    ds.set_auto_maskandscale(False)
    try:
        if "data_model" in entry and ds.data_model != entry["data_model"]:
            fail(path, "data_model mismatch", entry["data_model"], ds.data_model)

        for dim in entry.get("dimensions", []):
            actual = ds.dimensions.get(dim["name"])
            if actual is None:
                fail(path, f"missing dimension {dim['name']!r}", dim, "<absent>")
                continue
            if len(actual) != dim["size"]:
                fail(path, f"dimension {dim['name']!r} size", dim["size"], len(actual))
            if actual.isunlimited() != dim.get("unlimited", False):
                fail(path, f"dimension {dim['name']!r} unlimited", dim.get("unlimited", False), actual.isunlimited())

        for group in entry.get("groups", []):
            node = ds
            try:
                for part in group.split("/"):
                    node = node.groups[part]
            except KeyError:
                fail(path, f"missing group {group!r}", group, "<absent>")

        if "var_order" in entry:
            actual_order = list(ds.variables.keys())
            if actual_order != entry["var_order"]:
                fail(path, "variable creation order mismatch", entry["var_order"], actual_order)

        check_attributes(path, "global", entry.get("attributes", {}), lambda n: ds.getncattr(n))

        for spec in entry.get("variables", []):
            try:
                group, leaf = resolve_nc_group(ds, spec["name"])
                var = group.variables[leaf]
            except KeyError:
                fail(path, f"missing variable {spec['name']!r}", spec["name"], "<absent>")
                continue
            var.set_auto_maskandscale(False)
            if "dtype" in spec:
                expected_dtype = spec["dtype"]
                actual_dtype = "str" if var.dtype is str else np.dtype(var.dtype).str.lstrip("<>=|")
                raw_dtype = "str" if var.dtype is str else np.dtype(var.dtype).str
                if expected_dtype not in (actual_dtype, raw_dtype):
                    fail(path, f"variable {spec['name']!r} dtype", expected_dtype, actual_dtype)
            if "shape" in spec and list(var.shape) != spec["shape"]:
                fail(path, f"variable {spec['name']!r} shape", spec["shape"], list(var.shape))
            if "dimensions" in spec and list(var.dimensions) != spec["dimensions"]:
                fail(path, f"variable {spec['name']!r} dimensions", spec["dimensions"], list(var.dimensions))
            if spec.get("check_values", True):
                check_values(path, f"variable {spec['name']!r}", spec, var[...])
            check_attributes(
                path,
                f"variable {spec['name']!r}",
                spec.get("attributes", {}),
                lambda n, v=var: v.getncattr(n),
            )
    finally:
        ds.close()

    if entry.get("scales"):
        validate_scales(path, entry["scales"])
    _check_xarray_roundtrip(path, entry)


def validate_scales(path: Path, checks: list[dict]) -> None:
    try:
        import h5py
    except ImportError:
        out = _run_cli_tool(path, ["h5dump", "-p", "-H", str(path)])
        if out is None:
            return
        for check in checks:
            scale_leaf = check["scale"].split("/")[-1]
            if scale_leaf not in out:
                fail(path, f"h5dump missing scale {check['scale']!r}", scale_leaf, "<absent>")
        return

    with h5py.File(path, "r") as f:
        for check in checks:
            var = f[check["variable"]]
            scale = f[check["scale"]]
            idx = check["dim_index"]
            if not h5py.h5ds.is_scale(scale.id):
                fail(path, f"{check['scale']!r} is not a dimension scale", True, False)
                continue
            attached = h5py.h5ds.is_attached(var.id, scale.id, idx)
            if not attached:
                fail(
                    path,
                    f"scale {check['scale']!r} not attached to {check['variable']!r} dim {idx}",
                    True,
                    False,
                )


def _has_tagged_opaque_type(tid) -> bool:
    import h5py

    cls = tid.get_class()
    if cls == h5py.h5t.OPAQUE:
        return bool(tid.get_tag())
    if cls == h5py.h5t.COMPOUND:
        return any(
            _has_tagged_opaque_type(tid.get_member_type(i)) for i in range(tid.get_nmembers())
        )
    if cls == h5py.h5t.ARRAY:
        return _has_tagged_opaque_type(tid.get_super())
    return False


def _read_hdf5_dataset(ds):
    import h5py

    tid = ds.id.get_type()
    if _has_tagged_opaque_type(tid):
        # HDF5 2.0 (bundled with h5py 3.16+) requires matching H5T_OPAQUE tags
        # between the file datatype and memory datatype. High-level ds[...]
        # constructs an untagged opaque memory type from NumPy void dtypes, so
        # read tagged opaque payloads using the dataset's native file datatype.
        arr = np.empty(ds.shape, dtype=ds.dtype)
        if arr.size > 0:
            ds.id.read(h5py.h5s.ALL, h5py.h5s.ALL, arr, mtype=tid)
        return arr[()] if ds.shape == () else arr
    return ds[...] if ds.shape != () else ds[()]


def validate_hdf5(path: Path, entry: dict) -> None:
    import h5py

    _check_hdf5_eof(path, entry)
    if entry.get("cli_checks", True):
        _run_cli_tool(path, ["h5dump", "-pH", str(path)])
        _run_cli_tool(path, ["h5ls", "-r", str(path)])
        _run_cli_tool(path, ["h5stat", str(path)])

    with h5py.File(path, "r") as f:
        for group in entry.get("groups", []):
            if group not in f or not isinstance(f[group], h5py.Group):
                fail(path, f"missing group {group!r}", group, "<absent>")

        check_attributes(path, "root", entry.get("attributes", {}), lambda n: f.attrs[n])

        for group, attrs in entry.get("group_attributes", {}).items():
            if group not in f:
                fail(path, f"missing group {group!r} for attributes", group, "<absent>")
                continue
            check_attributes(path, f"group {group!r}", attrs, lambda n, g=f[group]: g.attrs[n])

        for spec in entry.get("datasets", []):
            name = spec["name"]
            if name not in f:
                fail(path, f"missing dataset {name!r}", name, "<absent>")
                continue
            ds = f[name]
            if "dtype" in spec:
                if spec["dtype"] == "str":
                    if h5py.check_string_dtype(ds.dtype) is None:
                        fail(path, f"dataset {name!r} dtype", "str", str(ds.dtype))
                elif spec["dtype"] == "enum":
                    if h5py.check_enum_dtype(ds.dtype) is None:
                        fail(path, f"dataset {name!r} dtype", "enum", str(ds.dtype))
                elif spec["dtype"] == "opaque":
                    if ds.dtype.kind != "V":
                        fail(path, f"dataset {name!r} dtype", "opaque(V)", str(ds.dtype))
                elif spec["dtype"] == "compound":
                    if ds.dtype.names is None:
                        fail(path, f"dataset {name!r} dtype", "compound", str(ds.dtype))
                elif str(ds.dtype) != str(np.dtype(spec["dtype"])):
                    fail(path, f"dataset {name!r} dtype", str(np.dtype(spec["dtype"])), str(ds.dtype))
            if "shape" in spec:
                actual_shape = list(ds.shape) + list(ds.dtype.shape)
                if actual_shape != spec["shape"]:
                    fail(path, f"dataset {name!r} shape", spec["shape"], actual_shape)
            if "maxshape" in spec:
                expected = [None if m is None else m for m in spec["maxshape"]]
                actual = [None if m is None else m for m in ds.maxshape]
                if expected != actual:
                    fail(path, f"dataset {name!r} maxshape", expected, actual)
            if "layout" in spec:
                plist = ds.id.get_create_plist()
                layout = {
                    h5py.h5d.COMPACT: "compact",
                    h5py.h5d.CONTIGUOUS: "contiguous",
                    h5py.h5d.CHUNKED: "chunked",
                }.get(plist.get_layout(), "unknown")
                if layout != spec["layout"]:
                    fail(path, f"dataset {name!r} layout", spec["layout"], layout)
            if "fill_time" in spec:
                plist = ds.id.get_create_plist()
                ft_map = {
                    h5py.h5d.FILL_TIME_NEVER: "never",
                    h5py.h5d.FILL_TIME_IFSET: "ifset",
                    h5py.h5d.FILL_TIME_ALLOC: "always",
                }
                actual_ft = ft_map.get(plist.get_fill_time(), "unknown")
                if actual_ft != spec["fill_time"]:
                    fail(path, f"dataset {name!r} fill_time", spec["fill_time"], actual_ft)
            if "chunks" in spec and (ds.chunks is None or list(ds.chunks) != spec["chunks"]):
                fail(path, f"dataset {name!r} chunks", spec["chunks"], None if ds.chunks is None else list(ds.chunks))
            filters = spec.get("filters")
            if filters is not None:
                if "deflate" in filters:
                    expected = filters["deflate"]
                    actual = ds.compression_opts if ds.compression == "gzip" else None
                    if expected is None:
                        if ds.compression == "gzip":
                            fail(path, f"dataset {name!r} unexpectedly deflated", None, actual)
                    elif ds.compression != "gzip" or actual != expected:
                        fail(path, f"dataset {name!r} deflate level", expected, actual)
                if "shuffle" in filters and ds.shuffle != filters["shuffle"]:
                    fail(path, f"dataset {name!r} shuffle", filters["shuffle"], ds.shuffle)
                if "fletcher32" in filters and ds.fletcher32 != filters["fletcher32"]:
                    fail(path, f"dataset {name!r} fletcher32", filters["fletcher32"], ds.fletcher32)
            if "fillvalue" in spec and spec["fillvalue"] is not None:
                actual = ds.fillvalue
                if not attrs_equal(spec["fillvalue"], actual):
                    fail(path, f"dataset {name!r} fillvalue", spec["fillvalue"], normalize_attr(actual))
            if spec.get("check_values", True):
                check_values(path, f"dataset {name!r}", spec, _read_hdf5_dataset(ds))
            check_attributes(path, f"dataset {name!r}", spec.get("attributes", {}), lambda n, d=ds: d.attrs[n])

    if entry.get("scales"):
        validate_scales(path, entry["scales"])


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        print(f"manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checked = 0
    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file():
            fail(entry["path"], "file missing", entry["path"], "<absent>")
            continue
        try:
            if entry["kind"] == "netcdf":
                validate_netcdf(path, entry)
            elif entry["kind"] == "hdf5":
                validate_hdf5(path, entry)
            else:
                fail(entry["path"], "unknown kind", "netcdf|hdf5", entry["kind"])
        except Exception as exc:  # noqa: BLE001
            detail = f"{exc}\n{traceback.format_exc()}"
            fail(entry["path"], f"reference library raised {type(exc).__name__}", "clean open/read", detail)
        checked += 1

    if failures:
        print(f"FAILED: {len(failures)} mismatch(es) across {checked} file(s)\n", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"OK: {checked} file(s) validated against reference libraries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
