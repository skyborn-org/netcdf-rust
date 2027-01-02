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
- `tools/fast_verify.py` is the single verification gate shared by
  `.pre-commit-config.yaml`, `.github/workflows/ci.yml` (`hygiene-check` and
  `rust-quality`), and local runs. Install git hooks once per clone:
  - `pre-commit install`
  - `pre-commit run --all-files`
- Primary verification commands (zero bytecode / zero caches):
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --skip-rust --no-pytest` (diff-aware static gate, including `tools/check_contrast.py` for docs, contrast script, and HTML repr edits; add `--ramdisk` on macOS for light RAM-backed Cargo checks, and offload heavy Rust/pytest runs to Linux/CI or dedicated compute nodes)
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene` (direct `ruff check --no-cache src tests tools benchmarks`, `ruff format --check --no-cache src tests tools benchmarks`, `mypy --no-incremental --cache-dir /dev/null` for Python 3.10 & 3.12 on `src/netcdfrust src/netcdfx`, `actionlint`, `tools/check_contrast.py`, and `tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 0.2 --jscpd`)
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk` (on macOS wraps cargo with `./tools/with_ramdisk.sh`; runs rustfmt across workspace, `rust/netcdf-c-abi`, `rust/netcdf-wasm`, and `fuzz`; rustdoc `-D warnings`; full Clippy Tier 1 & 2 feature/target matrix; and `wasm32-unknown-unknown` check — offload heavy runs to Linux/CI or dedicated compute resources)
- `tools/check_ci_guardrails.py` enforces privacy, lazy imports,
  `dead_code`/safety-allow bans, test naming, fuzz coverage, workflow pinning,
  standalone crate manifest coverage (every `[workspace].exclude` directory
  with a `Cargo.toml` must be covered in `.github/workflows/security.yml` and
  `.github/dependabot.yml`), PR-diff hygiene, oversized-file growth advisories
  (>3000 LOC), fail-closed Linux ELF symbol/size profiling (`--elf-profile`),
  and the built-in pure-Python copy-paste duplication gate
  (`--cpd-threshold 0.2 --jscpd`).
- Local Linux ELF symbol & size profile (mirrors CI `python-test` / `build_linux`
  Rayon symbol gate; build an unstripped `.so` snapshot before
  `maturin build --strip`, profile it, then delete the snapshot):
  ```bash
  CARGO_PROFILE_RELEASE_STRIP=none PYO3_PYTHON="$(command -v python3)" \
    cargo build --release -p netcdf-rust-py --lib
  cp -f target/release/lib_netcdfrust_rs.so "${TMPDIR:-/tmp}/lib_netcdfrust_rs.unstripped.so"
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py \
    --elf-profile "${TMPDIR:-/tmp}/lib_netcdfrust_rs.unstripped.so" \
    --max-rayon-syms 320
  rm -f "${TMPDIR:-/tmp}/lib_netcdfrust_rs.unstripped.so"
  ```
  For `dist` profile verification (release wheel budget `275`), substitute
  `CARGO_PROFILE_DIST_STRIP=none`, `--profile dist`,
  `target/dist/lib_netcdfrust_rs.so`, and `--max-rayon-syms 275` (optionally
  pass `--wheel path/to.whl --max-wheel-bytes 6815744`).
- Standalone crate security checks (run on Linux/CI or dedicated compute
  resources — or wrap with `./tools/with_ramdisk.sh` on macOS — before changing
  dependencies in `rust/netcdf-c-abi`, `rust/netcdf-wasm`, or `fuzz`; mirrors
  `.github/workflows/security.yml` without committing standalone lockfiles):
  ```bash
  for dir in rust/netcdf-c-abi rust/netcdf-wasm fuzz; do
    (
      set -euo pipefail
      trap "rm -f ${dir}/Cargo.lock" EXIT
      cargo generate-lockfile --manifest-path "${dir}/Cargo.toml"
      cargo audit --file "${dir}/Cargo.lock"
      cargo deny --manifest-path "${dir}/Cargo.toml" --config deny.toml check advisories licenses bans sources
    )
  done
  ```
- Source distribution (`sdist`) build & unpacked rebuild smoke test (mirrors CI `build_sdist`; run on Linux/CI or dedicated compute resources — or wrap with `./tools/with_ramdisk.sh` on macOS — with bytecode disabled):
  ```bash
  ./tools/with_ramdisk.sh sh -c '
    set -euo pipefail
    PYTHONDONTWRITEBYTECODE=1 maturin sdist --out "$TMPDIR/sdist-out"
    mkdir -p "$TMPDIR/sdist-verify/src" "$TMPDIR/sdist-verify/target"
    tar -xzf "$TMPDIR/sdist-out"/netcdf_rust-*.tar.gz -C "$TMPDIR/sdist-verify/src"
    UNPACKED=$(find "$TMPDIR/sdist-verify/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)
    cd "$TMPDIR/sdist-verify"
    python3 -B -m venv "$TMPDIR/sdist-verify/venv"
    "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir "maturin>=1.0,<2.0" numpy xarray
    CARGO_TARGET_DIR="$TMPDIR/sdist-verify/target" PYTHONDONTWRITEBYTECODE=1 \
      "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir --no-build-isolation --no-deps "$UNPACKED"
    PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/sdist-verify/venv/bin/python" -B -c "import netcdfrust, netcdfx; print(netcdfrust.__version__)"
  '
  ```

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
- Run `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene`
  (runs `ruff check --no-cache src tests tools benchmarks`,
  `ruff format --check --no-cache src tests tools benchmarks`, `mypy` 3.10 and
  3.12 on `src/netcdfrust src/netcdfx` with `--no-incremental --cache-dir /dev/null`,
  `actionlint`, `tools/check_contrast.py`, and `tools/check_ci_guardrails.py --cpd --cpd-threshold 0.2 --jscpd`).
  To auto-format Python files locally, run `ruff format --no-cache src tests tools benchmarks`.
- Run the zero-C-library pytest suite on Linux/CI or dedicated remote compute
  resources — or wrap with `./tools/with_ramdisk.sh` on macOS (never directly
  on local host SSD, matching the `python-test` CI step):
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v \
    tests/test_imports.py \
    tests/test_fast_verify.py \
    tests/test_typing_and_stubs.py \
    tests/test_reader_and_xarray.py \
    tests/test_slicing_and_dtypes.py \
    tests/test_xarray_store_and_pool.py \
    tests/test_windows_path_behavior.py
  ```
- External writer oracle validation (run on Linux/CI or dedicated compute
  resources — or wrap with `./tools/with_ramdisk.sh` on macOS — matching
  `.github/workflows/external-oracle.yml`, which triggers on `pull_request`
  and `push` to `main` touching writer crates, their upstream workspace
  dependencies `hdf5-core`/`hdf5-reader`/`io-guard`/`netcdf-core`/`netcdf-reader`,
  and root `Cargo.toml`/`Cargo.lock`):
  - Install pinned oracle dependencies in an isolated environment: `python3 -B -m pip install -r requirements-oracle.txt`
  - Validate `hdf5-writer` against `libhdf5`/`h5py`:
    `NETCDF_RUST_EXTERNAL_VALIDATION=1 NETCDF_RUST_VALIDATOR_PYTHON=python3 NETCDF_RUST_VALIDATION_EXPORT="${TMPDIR:-.}/exported-oracle-hdf5-writer" cargo test -p hdf5-writer --test external_validation -- --ignored`
  - Validate `netcdf-writer` against `libnetcdf`/`netCDF4`:
    `NETCDF_RUST_EXTERNAL_VALIDATION=1 NETCDF_RUST_VALIDATOR_PYTHON=python3 NETCDF_RUST_VALIDATION_EXPORT="${TMPDIR:-.}/exported-oracle-netcdf-writer" cargo test -p netcdf-writer --test external_validation -- --ignored`
  - Run archival structural & CLI audit on exported fixtures (CI fails closed
    with exit code `1` if external validation succeeds without exporting
    fixtures):
    `python3 -B tools/validate_archival_oracle.py "${TMPDIR:-.}/exported-oracle-hdf5-writer" --fail-on-warning --json` (and `"${TMPDIR:-.}/exported-oracle-netcdf-writer"`; add `--require-tool h5stat ...` when HDF5/NetCDF CLI tools are installed).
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
- Documentation build (mirrors CI `docs-build` and `.readthedocs.yaml` without compiling Rust; run in Linux CI or an isolated venv on remote compute, or on macOS strictly via `./tools/with_ramdisk.sh`):
  ```bash
  ./tools/with_ramdisk.sh sh -c '
    python3 -B -m venv "$TMPDIR/docs-venv" &&
    "$TMPDIR/docs-venv/bin/python" -B -m pip install --no-cache-dir -r docs/requirements.txt &&
    PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/docs-venv/bin/python" -B tools/build_docs.py --output "$TMPDIR/netcdf-rust-docs-html"
  '
  ```
- Run `netcdf-rust doctor --json` (or `netcdfrust.doctor()`) to inspect
  linkage, active `resource_budget`, CPU/NUMA/memory probes, and xarray setup.
