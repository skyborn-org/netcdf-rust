#!/usr/bin/env python3
"""Verify every prototype declared in include/netcdf.h is exported by the built cdylib
and matches expected ctypes signatures against a classic and NetCDF-4 fixture."""

from __future__ import annotations

import ctypes
import pathlib
import re
import sys

sys.dont_write_bytecode = True

TYPED_SUFFIXES = (
    "schar",
    "uchar",
    "short",
    "ushort",
    "int",
    "uint",
    "longlong",
    "ulonglong",
    "float",
    "double",
    "text",
    "string",
)


def parse_header_symbols(header_path: pathlib.Path) -> list[str]:
    text = header_path.read_text(encoding="utf-8")
    names: list[str] = []
    for match in re.finditer(r"^\s*(?:const\s+char\s*\*|int)\s*(nc_[a-z0-9_]+)\s*\(", text, re.M):
        names.append(match.group(1))
    if "NETCDF_RUST_DECL_TYPED_READERS(" in text:
        for suffix in TYPED_SUFFIXES:
            for prefix in ("nc_get_var_", "nc_get_vara_", "nc_get_vars_", "nc_get_var1_", "nc_get_att_"):
                names.append(f"{prefix}{suffix}")
    if "NETCDF_RUST_DECL_TYPED_WRITERS(" in text:
        for suffix in TYPED_SUFFIXES:
            for prefix in ("nc_put_var_", "nc_put_vara_", "nc_put_vars_", "nc_put_var1_"):
                names.append(f"{prefix}{suffix}")
    if "NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(" in text:
        for suffix in TYPED_SUFFIXES[:-2]:
            names.append(f"nc_put_att_{suffix}")
    return sorted(set(names))


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 5):
        print(
            "usage: check_abi_symbols.py <netcdf.h> <libnetcdf_c_abi.so> [<classic.nc> <nc4.nc>]",
            file=sys.stderr,
        )
        return 2
    header = pathlib.Path(argv[1])
    lib_path = pathlib.Path(argv[2])
    symbols = parse_header_symbols(header)
    lib = ctypes.CDLL(str(lib_path))

    missing = [name for name in symbols if not hasattr(lib, name)]
    if missing:
        print(f"ERROR: missing exported symbols: {missing}", file=sys.stderr)
        return 1

    lib.nc_inq_libvers.restype = ctypes.c_char_p
    vers = lib.nc_inq_libvers()
    if not vers:
        print("ERROR: nc_inq_libvers returned empty", file=sys.stderr)
        return 1

    if len(argv) == 5:
        lib.nc_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.nc_open.restype = ctypes.c_int
        lib.nc_close.argtypes = [ctypes.c_int]
        lib.nc_close.restype = ctypes.c_int
        lib.nc_inq_format.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.nc_inq_format.restype = ctypes.c_int
        lib.nc_inq_varid.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        lib.nc_inq_varid.restype = ctypes.c_int
        lib.nc_get_var_double.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.nc_get_var_double.restype = ctypes.c_int
        lib.nc_get_var_float.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        lib.nc_get_var_float.restype = ctypes.c_int
        lib.nc_inq_var_zstd.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.nc_inq_var_zstd.restype = ctypes.c_int
        lib.nc_inq_var_quantize.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.nc_inq_var_quantize.restype = ctypes.c_int
        lib.nc_inq_var_fletcher32.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.nc_inq_var_fletcher32.restype = ctypes.c_int

        for fixture, expected_fmt, var_name in (
            (argv[3], 1, b"temp"),
            (argv[4], 3, b"field"),
        ):
            ncid = ctypes.c_int()
            assert lib.nc_open(fixture.encode(), 0, ctypes.byref(ncid)) == 0
            fmt = ctypes.c_int()
            assert lib.nc_inq_format(ncid.value, ctypes.byref(fmt)) == 0
            assert fmt.value == expected_fmt, f"{fixture}: expected fmt {expected_fmt}, got {fmt.value}"
            varid = ctypes.c_int()
            assert lib.nc_inq_varid(ncid.value, var_name, ctypes.byref(varid)) == 0
            if expected_fmt == 1:
                buf = (ctypes.c_double * 12)()
                assert lib.nc_get_var_double(ncid.value, varid.value, buf) == 0
                assert list(buf)[0] == 10.0 and list(buf)[-1] == 120.75
            else:
                buf_f = (ctypes.c_float * 24)()
                assert lib.nc_get_var_float(ncid.value, varid.value, buf_f) == 0
                assert list(buf_f)[0] == 0.0 and list(buf_f)[-1] == 11.5
                has_z = ctypes.c_int()
                z_lvl = ctypes.c_int()
                q_mode = ctypes.c_int()
                q_nsd = ctypes.c_int()
                fletch = ctypes.c_int()
                assert lib.nc_inq_var_zstd(ncid.value, varid.value, ctypes.byref(has_z), ctypes.byref(z_lvl)) == 0
                assert lib.nc_inq_var_quantize(ncid.value, varid.value, ctypes.byref(q_mode), ctypes.byref(q_nsd)) == 0
                assert lib.nc_inq_var_fletcher32(ncid.value, varid.value, ctypes.byref(fletch)) == 0
            assert lib.nc_close(ncid.value) == 0

    print(f"ABI_SYMBOLS_OK count={len(symbols)} vers={vers.decode()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
