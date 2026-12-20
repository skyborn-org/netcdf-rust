# AGENTS.md

Contributor and coding-agent invariants for `netcdf-rust`.

## Correctness first

- NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) read/write results must match the
  reference `libnetcdf` bit-for-bit (values, dtypes, shapes, attributes, fill
  values, unlimited dimensions). Verify with `tests/oracle` and
  `tools/check_regression.py` (finite / max_abs / RMSE gate; thresholds are 0).
- A fix for one entry point must be swept across its siblings (classic vs
  NetCDF-4, single read vs slice/parallel/streaming, Rust vs Python API).
- Never regress hot-path read speed relative to `libnetcdf`; performance-sensitive
  changes need a before/after benchmark in the PR.

## Untrusted input

All file bytes are untrusted. In production code (`--lib --bins`):

- no `unwrap`, `expect`, `panic!`, `todo!`, `unimplemented!`;
- bound every allocation derived from a header field before allocating;
- use checked arithmetic and `try_from` casts instead of `as` for sizes/offsets;
- every `unsafe` block carries a `// SAFETY:` comment.

CI enforces this with two Clippy tiers (see `.github/workflows/ci.yml`) and
`clippy.toml` (`disallowed-methods`). Fuzz targets live in the standalone
`fuzz/` crate (excluded from the workspace and from wheels).

## Lints & duplication

- No bare `#[allow(clippy::...)]` for safety lints and no
  `#[allow(dead_code)]` anywhere in `rust/`. Use
  `#[expect(clippy::..., reason = "...")]` or fix the code.
- `tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 1.0`
  enforces privacy, lazy imports, `dead_code`/safety-allow bans, test naming,
  fuzz coverage, PR-diff hygiene, oversized-file growth advisories (>3000 LOC),
  and the built-in pure-Python copy-paste duplication gate.

## Test naming

- Name test files (`tests/*.py`, `rust/*/tests/*.rs`) and test functions/classes/modules
  after the domain feature or contract under test (for example
  `test_slicing_and_dtypes.py`, `test_xarray_store_and_pool.py`).
- Do not use catch-all or tracking tokens: `test_regressions*`, `issue`,
  `milestone`, `audit`, `wave`, `batch`, `phase<N>`, `stage<N>`, `pr<N>`,
  `bug<N>`, `p0_`/`p1_`/`p2_`, `w<N>_`, or issue-numbered suffixes (`test_*_42.py`).
  Legitimate HDF5 domain terms such as `phase_change` and `intermediate_stages`
  are allowed.

## Python

- `import netcdfrust` and `netcdf-rust --version` must not import NumPy or
  xarray: keep those imports lazy in `__init__.py` and `cli.py` (ruff `TID251`).
- Run `ruff check --no-cache src tests tools` and `mypy src/netcdfrust` (3.10 and 3.12).
- Always run Python with `-B` and avoid writing bytecode or caches.

## Public repository hygiene

- No local absolute paths, usernames, host or node names, or private
  directories in code, docs, commits, issues or PRs.
- Inside `$...$` math never use identifiers containing `_`; put code
  identifiers in backticks outside the math.
- Heavy builds and numerical test runs belong on dedicated compute resources,
  not on a laptop SSD; `tools/with_ramdisk.sh` provides a RAM-backed target dir
  for light local checks on macOS.

## Documentation & diagnostics

- See `ARCHITECTURE.md`, `CONTRIBUTING.md`, `llms.txt`, and `docs/index.md`.
- Run `netcdf-rust doctor --json` (or `netcdfrust.doctor()`) to inspect
  linkage, active `resource_budget`, CPU/NUMA/memory probes, and xarray setup.
