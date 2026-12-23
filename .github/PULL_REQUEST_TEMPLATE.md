## Summary

Describe the problem solved or improvement made by this pull request.

## Checklist

- [ ] Changes are cleanly scoped to this PR (and verified across sibling entry points if fixing a bug)
- [ ] Single-source versioning preserved (`Cargo.toml` `[workspace.package].version`, `pyproject.toml` `dynamic = ["version"]`, `version.workspace = true` in `rust/*/Cargo.toml`)
- [ ] No local machine paths, hostnames, temporary files, `__pycache__/`, or `target/` artifacts committed
- [ ] `cargo fmt --all -- --check` and two-tier `cargo clippy` pass without warnings
- [ ] `cargo test --profile fast-test --workspace --exclude netcdf-rust-py` passes
- [ ] `ruff check --no-cache src tests tools benchmarks`, `mypy`, and `python3 -B tools/check_ci_guardrails.py --base-ref origin/main --cpd` pass
- [ ] `pytest -p no:cacheprovider` / C-oracle parity verified where applicable (`tools/check_regression.py` / `tests/oracle/`)
- [ ] Compiled wheel (`<= 6 MiB`) preserves zero `libnetcdf` / `libhdf5` dynamic linkage and lazy NumPy/xarray startup imports
