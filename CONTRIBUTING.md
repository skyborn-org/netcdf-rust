# Contributing

Thank you for contributing to `netcdf-rust`.

## Prerequisites

- Rust stable (`>= 1.95`) with `rustfmt` and `clippy`.
- Python `>= 3.10` with `maturin`, `ruff`, and `mypy` for Python bindings.
- Optional reference libraries (`netCDF4`, `h5netcdf`, `h5py`, `ncdump`, `h5dump`) for oracle validation and benchmarks.

## Verification checks

All verification commands avoid Python bytecode and disk caches. On macOS, wrap
any local Cargo checks with `./tools/with_ramdisk.sh` (or pass `--ramdisk`) and
run heavy Rust builds, `pytest`, and numerical/oracle suites on Linux CI or
dedicated compute nodes rather than a laptop SSD:

```bash
# Static Python hygiene gate (Ruff, Mypy 3.10 & 3.12, actionlint, guardrails & CPD)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene

# Equivalent standalone static commands
ruff check --no-cache src tests tools benchmarks
mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir /dev/null src/netcdfrust src/netcdfx
mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/netcdfrust src/netcdfx
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 0.2

# Rust quality gate (use --ramdisk on macOS, or run on Linux / dedicated compute)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk

# Rust and Python test suites (run on Linux CI / dedicated compute; use ./tools/with_ramdisk.sh on macOS)
./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude netcdf-rust-py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/
```

## External C-oracle validation

Run the writer validation matrix against `netCDF4`, `h5py`, `xarray`, `ncdump`, and `h5dump`
on Linux CI or a dedicated compute node (using `./tools/with_ramdisk.sh` if invoked on macOS):

```bash
NETCDF_RUST_EXTERNAL_VALIDATION=1 NETCDF_RUST_VALIDATOR_PYTHON=python3 \
  ./tools/with_ramdisk.sh cargo test -p hdf5-writer -p netcdf-writer --test external_validation -- --ignored
```

## Coding invariants

- Keep `netcdf-rust` free of `libnetcdf`/`libhdf5` linkage in all workspace crates and Python wheels.
- Treat all input bytes as untrusted: enforce `SecurityLimits`, checked arithmetic, and panic-free parsers.
- Keep `import netcdfrust` and `netcdf-rust --version` free of eager NumPy/xarray imports.
- Name test files and test functions after the domain contract under test.
- Never commit local absolute paths, usernames, hostnames, or private environment details.
- See `AGENTS.md` for the complete invariant checklist.
