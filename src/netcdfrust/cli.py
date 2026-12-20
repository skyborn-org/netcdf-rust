"""Minimal CLI entrypoint for inspecting NetCDF files without C libraries."""

from __future__ import annotations

import argparse
import sys



def _add_diff_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    diff_parser = sub.add_parser(
        "diff",
        aliases=["compare"],
        help="Compare schema and numerical payloads of two NetCDF files.",
    )
    diff_parser.add_argument("left", help="Path to the left NetCDF file.")
    diff_parser.add_argument("right", help="Path to the right NetCDF file.")
    diff_parser.add_argument(
        "-m",
        "--header-only",
        "--metadata",
        dest="metadata",
        action="store_true",
        help="Compare metadata/schema only (combine with -d for both).",
    )
    diff_parser.add_argument(
        "-d",
        "--data-only",
        "--data",
        dest="data",
        action="store_true",
        help="Compare variable data payloads only (combine with -m for both).",
    )
    diff_parser.add_argument("--ignore-format", action="store_true", help="Ignore container format kind.")
    diff_parser.add_argument(
        "-g",
        "--global-attrs",
        dest="global_attrs",
        action="store_true",
        help="Explicitly include global/group attributes (default).",
    )
    diff_parser.add_argument(
        "--ignore-global-attrs",
        action="store_true",
        help="Skip global/group attribute comparisons.",
    )
    diff_parser.add_argument(
        "-A",
        "--ignore-all-attrs",
        action="store_true",
        help="Skip all global, group, and variable attribute comparisons.",
    )
    diff_parser.add_argument(
        "-G",
        "--groups",
        dest="groups",
        action="store_true",
        help="Recursively compare NetCDF-4 subgroups (default).",
    )
    diff_parser.add_argument("--no-groups", action="store_true", help="Compare root group only.")
    diff_parser.add_argument("--check-chunking", action="store_true", help="Compare variable chunk shapes.")
    diff_parser.add_argument(
        "--ignore-attr",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Ignore attribute name matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-v",
        "--include-var",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Include only variables matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-V",
        "--exclude-var",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Exclude variables matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-f",
        "--force-dtype",
        action="store_true",
        help="Compare mismatched numeric dtypes by promoting to float64/i128.",
    )
    diff_parser.add_argument("-t", "--atol", type=float, default=0.0, help="Absolute tolerance.")
    diff_parser.add_argument("-T", "--rtol", type=float, default=0.0, help="Relative tolerance.")
    diff_parser.add_argument("--max-ulp", type=int, default=None, help="Maximum IEEE-754 ULP distance.")
    diff_parser.add_argument(
        "-N",
        "--equal-nan",
        dest="equal_nan",
        action="store_true",
        default=True,
        help="Treat NaN == NaN at matching indices (default).",
    )
    diff_parser.add_argument(
        "--no-equal-nan",
        dest="equal_nan",
        action="store_false",
        help="Treat NaN vs NaN as a mismatch.",
    )
    diff_parser.add_argument("--check-nan-payload", action="store_true", help="Compare NaN bit payloads.")
    diff_parser.add_argument("--check-signed-zero", action="store_true", help="Distinguish -0.0 and +0.0.")
    diff_parser.add_argument("--no-fill-mask", action="store_true", help="Disable _FillValue mask parity.")
    diff_parser.add_argument("--max-diff", type=int, default=None, help="Stop per variable after N diffs.")
    diff_parser.add_argument("-q", "--quiet", action="store_true", help="Stop at the first mismatch.")
    diff_parser.add_argument("-S", "--stats", action="store_true", help="Include summary statistics.")
    diff_parser.add_argument("--threads", type=int, default=None, help="Worker thread count.")
    diff_parser.add_argument(
        "--slab-budget",
        type=int,
        default=16 * 1024 * 1024,
        help="Per-worker left+right slab memory budget in bytes.",
    )
    diff_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Report output format.",
    )
    diff_parser.add_argument("--json", action="store_true", help="Alias for --format json.")


def _add_cf_check_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cf_parser = sub.add_parser("cf-check", help="Validate a NetCDF file against CF Conventions (1.0-1.12).")
    cf_parser.add_argument("path", help="Path to the NetCDF file.")
    cf_parser.add_argument("--cf-version", default=None, help="Target CF version profile (e.g. 1.12).")
    cf_parser.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        help="Report output format.",
    )
    cf_parser.add_argument("--strict", action="store_true", help="Return exit code 1 on warnings.")
    cf_parser.add_argument(
        "--check-coord-monotonic",
        action="store_true",
        help="Read coordinate variables to verify strict monotonicity and uniqueness.",
    )
    cf_parser.add_argument(
        "--no-recommended-metadata",
        action="store_true",
        help="Suppress info notices for missing recommended global attributes.",
    )
    cf_parser.add_argument(
        "--no-standard-names",
        action="store_true",
        help="Skip standard_name table lookup and canonical-unit compatibility checks.",
    )
    cf_parser.add_argument(
        "--standard-name-table",
        default=None,
        help="Path to an offline CF Standard Name Table XML file.",
    )


def _run_diff(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import compare_netcdf

    if args.metadata and not args.data:
        cmp_meta, cmp_data = True, False
    elif args.data and not args.metadata:
        cmp_meta, cmp_data = False, True
    else:
        cmp_meta, cmp_data = True, True

    try:
        report = compare_netcdf(
            args.left,
            args.right,
            compare_metadata=cmp_meta,
            compare_data=cmp_data,
            compare_format=not args.ignore_format,
            compare_global_attrs=not args.ignore_global_attrs,
            compare_attrs=not args.ignore_all_attrs,
            compare_groups=not args.no_groups,
            compare_chunking=args.check_chunking,
            ignore_attrs=args.ignore_attr or None,
            include_vars=args.include_var or None,
            exclude_vars=args.exclude_var or None,
            force_dtype_compare=args.force_dtype,
            atol=args.atol,
            rtol=args.rtol,
            max_ulp=args.max_ulp,
            equal_nan=args.equal_nan,
            check_nan_payload=args.check_nan_payload,
            check_signed_zero=args.check_signed_zero,
            check_fill_mask=not args.no_fill_mask,
            max_diffs_per_var=args.max_diff,
            quiet=args.quiet,
            slab_budget_bytes=args.slab_budget,
            num_threads=args.threads,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json or args.format == "json":
        print(report.to_json())
    else:
        print(report.to_text(), end="")
    return report.exit_code


def _run_cf_check(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import lint_cf

    try:
        report = lint_cf(
            args.path,
            cf_version=args.cf_version,
            strict=args.strict,
            check_coord_monotonic=args.check_coord_monotonic,
            check_recommended_metadata=not args.no_recommended_metadata,
            check_standard_names=not args.no_standard_names,
            standard_name_table_xml=args.standard_name_table,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(report.to_json())
    elif args.format == "sarif":
        print(report.to_sarif())
    else:
        print(report.to_text(), end="")
    return report.exit_code(args.strict)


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
    _add_diff_parser(sub)
    _add_cf_check_parser(sub)

    args = parser.parse_args(argv)
    if args.command in ("diff", "compare"):
        return _run_diff(args)
    if args.command == "cf-check":
        return _run_cf_check(args)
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
