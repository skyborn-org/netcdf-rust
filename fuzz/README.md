# netcdf-rust fuzz harness

Standalone `cargo-fuzz` crate (excluded from the root workspace, wheels, and
default CI builds). Every target caps input sizes and materialized elements so
single iterations stay bounded under `-rss_limit_mb=2048`.

## Targets

- `fuzz_hdf5_open_and_read`: HDF5 traversal, metadata, `chunk_manifest()`,
  typed reads (`i8..u64`, `f32`, `f64`, strings, raw/native bytes), `SliceInfo`
  hyperslabs, and `SecurityLimits::untrusted()`.
- `fuzz_netcdf_open_and_read`: Classic CDF-1/2/5 and NetCDF-4 metadata,
  `chunk_manifest()`, typed/string/UDT/slice reads, `cf::*` discovery, and
  `SecurityLimits::untrusted()`.
- `fuzz_classic_cdf_parse`: Classic/Offset64/CDF-5 header and read fuzzing.
- `fuzz_hdf5_filters`: Filter pipeline fuzzing with bounded output length.
- `fuzz_nc4_mutated_roundtrip`: Generated NetCDF-4 byte-mutation round-trips.
- `fuzz_cf_parsers`: Dedicated CF `time`, `crs`, `bounds`, `grid_mapping`,
  `flags`, `geometry`, `subsampling`, and `lint` parser fuzzing.
- `fuzz_diff_libnetcdf` (opt-in `--features diff-oracle`): Differential fuzzer
  linking system `libnetcdf` strictly inside `fuzz/` (never in workspace
  crates or Python wheels). Compares dimensions, variable counts, and numeric
  values (including NaN masks) whenever both readers accept an input.
- `fuzz_stateful_diff_writer` (opt-in `--features diff-oracle`): Stateful
  differential writer fuzzer executing identical multi-step operation sequences
  (nested groups, unlimited dimension appends, partial/strided chunk
  overwrites, compact<->dense/`OCHK` attribute mutations, object renames,
  filter/chunk variations, close-and-reopen checkpoints) concurrently against
  `netcdf-rust` and `libnetcdf` across Classic, Offset64, CDF-5, NetCDF-4, and
  `archival_nc4_classic`, with 4-way cross-read parity checks (`f64`
  `rtol=1e-11`, `atol=1e-12`, `equal_nan=true`).

## Running standard targets

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run fuzz_netcdf_open_and_read -- -max_len=65536 -rss_limit_mb=2048
cargo +nightly fuzz run fuzz_hdf5_open_and_read -- -max_len=65536 -rss_limit_mb=2048
cargo +nightly fuzz run fuzz_cf_parsers -- -max_len=65536 -rss_limit_mb=2048
```

## Running the differential oracle target

Install `libnetcdf-dev` (or platform equivalent providing `libnetcdf`), then:

```bash
cd fuzz
cargo +nightly fuzz run fuzz_diff_libnetcdf --features diff-oracle -- \
  -max_len=65536 -rss_limit_mb=2048
cargo +nightly fuzz run fuzz_stateful_diff_writer --features diff-oracle -- \
  -max_len=65536 -rss_limit_mb=2048
```

Set `NETCDF_DIFF_FUZZ_DIR` to point temporary oracle files at a dedicated
directory (e.g. RAM-backed storage).

To sanity-check that mismatch detection fires immediately, temporarily flip
one value in `verify_equal_f64_slice` (for example `rv + 1.0` against `cv`)
and run the target for a single seed; it must abort with
`differential value mismatch`.

## Deterministic CI smoke and archival stress tests

Standard `cargo test` and `pytest` replay adversarial limits, synthetic seeds,
and stateful/extreme-scale stress suites without nightly `cargo-fuzz`:

```bash
cargo test -p netcdf-ops --test security_limits_and_corpus
cargo test -p netcdf-writer --test stateful_diff_writer
cargo test -p netcdf-writer --test archival_stress
cargo test -p netcdf-writer --test archival_stress -- --ignored --nocapture
pytest tests/test_stateful_diff_writer.py
```
