# Contributing

Thank you for contributing to `netcdf-rust`.

## Prerequisites

- Rust stable (`>= 1.85`) with `rustfmt` and `clippy`.
- Python `>= 3.10` with `maturin`, `ruff`, and `mypy` for Python bindings.
- Optional reference libraries (`netCDF4`, `h5netcdf`, `h5py`, `ncdump`, `h5dump`) for oracle validation and benchmarks.

## Local checks

```bash
# Rust formatting, docs, and two-tier clippy checks
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude netcdf-rust-py --no-deps
cargo clippy --workspace --all-targets --profile fast-test -- \
  -A clippy::all -D clippy::correctness -D clippy::suspicious \
  -D clippy::todo -D clippy::unimplemented -D clippy::disallowed_methods
cargo clippy --workspace --lib --bins --profile fast-test -- \
  -A clippy::all -D clippy::correctness -D clippy::suspicious \
  -D clippy::panic -D clippy::panic_in_result_fn -D clippy::unwrap_used \
  -D clippy::expect_used -D clippy::checked_conversions \
  -D clippy::undocumented_unsafe_blocks -D clippy::todo \
  -D clippy::unimplemented -D clippy::disallowed_methods

# Rust tests (use tools/with_ramdisk.sh on macOS to avoid SSD churn)
cargo test --profile fast-test --workspace --exclude netcdf-rust-py

# Python lint, typecheck, and guardrails
ruff check --no-cache src tests tools
mypy --config-file pyproject.toml --no-incremental --cache-dir /dev/null src/netcdfrust
python3 -B tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 0.2
```

## External C-oracle validation

Run the writer validation matrix against `netCDF4`, `h5py`, `xarray`, `ncdump`, and `h5dump`:

```bash
NETCDF_RUST_EXTERNAL_VALIDATION=1 NETCDF_RUST_VALIDATOR_PYTHON=python3 \
  cargo test -p hdf5-writer -p netcdf-writer --test external_validation -- --ignored
```

## Coding invariants

- Keep `netcdf-rust` free of `libnetcdf`/`libhdf5` linkage in all workspace crates and Python wheels.
- Treat all input bytes as untrusted: enforce `SecurityLimits`, checked arithmetic, and panic-free parsers.
- Keep `import netcdfrust` and `netcdf-rust --version` free of eager NumPy/xarray imports.
- Name test files and test functions after the domain contract under test.
- Never commit local absolute paths, usernames, hostnames, or private environment details.
- See `AGENTS.md` for the complete invariant checklist.
