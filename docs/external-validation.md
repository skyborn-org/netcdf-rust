# External C-Oracle Validation & Parity Notes

`netcdf-rust` validates both readers and writers against canonical C libraries
(`libnetcdf`, `libhdf5`, `netCDF4-python`, `h5py`, `h5netcdf`, `xarray`,
`ncdump`, and `h5dump`) without linking any C library into the workspace crates
or Python wheels.

## Running writer validation

```bash
NETCDF_RUST_EXTERNAL_VALIDATION=1 NETCDF_RUST_VALIDATOR_PYTHON=python3 \
  cargo test -p hdf5-writer -p netcdf-writer --test external_validation -- --ignored
```

`testdata/validate_writer_files.py` checks:

- Exact file size equality against HDF5 superblock `eof_address`.
- Schema, shapes, dimensions, layouts, filters, fill modes (`FillTime::Never` /
  `FillTime::Always`), UDT payloads (`Enum`, `Opaque`, `Compound`, `VLen`,
  `Array`, `NC_CHAR`, `NC_STRING`), and creation order.
- `DIMENSION_LIST` / `REFERENCE_LIST` scale wiring via `h5py.h5ds` with
  graceful fallback to `h5dump -p -H` when `h5py` is absent.
- Optional `ncdump -s -h`, `h5dump -p -H`, `h5ls -r`, `h5stat`, and `xarray`
  round-trip checks (skipped gracefully when tools are absent; non-zero exits
  fail hard).

The `.github/workflows/external-oracle.yml` workflow triggers on `pull_request`
and `push` to `main` whenever writer crates (`hdf5-writer`, `netcdf-writer`),
their upstream workspace dependencies (`hdf5-core`, `hdf5-reader`, `io-guard`,
`netcdf-core`, `netcdf-reader`), root `Cargo.toml`/`Cargo.lock`, or oracle
tooling change, as well as on a weekly schedule and via manual
`workflow_dispatch`. The archival structural & CLI hygiene step fails closed
(exiting non-zero) if external validation succeeds without exporting fixture
files. On `push` to `main`, weekly schedules, and manual runs, the workflow
also runs the ABI-paired `HDF5 1.8 / 1.10 / 1.12 / 1.14` and `netcdf-c 4.4 /
4.7 / 4.9` matrix alongside `tools/validate_archival_oracle.py`. See [Writer
Compatibility & Maturity Matrix](writer_maturity_matrix.md) for the archival
tier classification and dual-validation soak protocol.

## Cross-mode reader consistency

`tests/oracle/test_cross_mode_consistency.py` compares `netcdf-rust` across
`storage_mode` (`file`, `mmap`, `block_cache`), `from_bytes`, thread counts
(`1T`/`4T`), and tight `resource_budget` streaming (with spy path assertions)
against both `engine="netcdf4"` and `engine="h5netcdf"`.

## Known upstream `libnetcdf` fixture notes

The following legacy fixtures under `testdata/netcdf4/` exhibit verified
upstream `libnetcdf` 4.10.0 / `netCDF4-python` 1.7.4 differences documented in
`tests/oracle/test_parity.py`:

- `nc4_szip.nc`: **Re-enabled** in `tests/oracle/test_parity.py` (passes exact
  array parity against `engine="netcdf4"` on `netCDF4` 1.7.4 / `libnetcdf`
  4.10.0 / `hdf5` 1.14.6).
- `nc4_groups.nc`: `libnetcdf` 4.10.x resolves the root dimension as `time = 3`
  (exposing `root_var` and `x` on `time`) rather than `x = 5` in this legacy
  fixture. Fresh multi-group files written with `netCDF4.Dataset` pass 100%
  parity.
- `nc4_descendant_unlimited.nc`: Multi-unlimited axis padding for `grid` and
  `sequences` differs between HDF5 fill values and `libnetcdf` 4.10.x trailing
  zero padding.
- `nc4_user_attribute_values.nc`: `netCDF4-python` / `xarray` raises
  `KeyError: "attribute b'opaque' has unsupported datatype"` when opening
  this file via `engine="netcdf4"`.
- `nc4_user_typed_attributes.nc`: `netCDF4-python` emits
  `UserWarning: WARNING: unsupported Compound type, skipping...` and returns an
  incompatible non-floating dtype representation for `quality` relative to
  `numpy.testing.assert_allclose`'s `isnan` check.
