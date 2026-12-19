"""Minimal CLI entrypoint for inspecting NetCDF files without C libraries."""

from __future__ import annotations

import argparse
import sys



def main(argv: list[str] | None = None) -> int:
    from ._netcdfrust_rs import __version__

    parser = argparse.ArgumentParser(
        prog="netcdf-rust",
        description="Inspect NetCDF-3/CDF-5 and NetCDF-4 (HDF5) files with pure Rust.",
    )
    parser.add_argument("--version", action="version", version=f"netcdf-rust {__version__}")
    sub = parser.add_subparsers(dest="command")
    info_parser = sub.add_parser("info", help="Print file format, dimensions, and variables.")
    info_parser.add_argument("path", help="Path to the NetCDF file.")
    info_parser.add_argument("--group", default=None, help="Optional NetCDF-4 group path.")

    args = parser.parse_args(argv)
    if args.command != "info":
        parser.print_help()
        return 0

    from .dataset import open as open_nc

    with open_nc(args.path, group=args.group) as ds:
        print(f"Format: {ds.file_format}")
        print("Dimensions:")
        for name, size in ds.dimensions.items():
            label = "UNLIMITED" if size is None else str(size)
            print(f"  {name}: {label}")
        print("Variables:")
        for name, var in ds.variables.items():
            print(f"  {name}{var.dimensions}: {var.dtype} shape={var.shape}")
        if ds.groups:
            print(f"Groups: {', '.join(ds.groups)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
