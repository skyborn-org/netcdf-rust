# Changelog

All notable changes to `netcdf-rust` are documented in this file.

## [0.1.0] - 2026-12-08

### Added

- Initial standalone Python + `xarray` release of `netcdf-rust` (`import netcdfrust`), structured after `skyborn-org/gribx` under Apache-2.0.
- Vendored and adapted pure-Rust `hdf5-core`, `hdf5-reader`, `hdf5-writer`, `netcdf-core`, `netcdf-reader`, and `netcdf-writer` crates (`roteiro-gis/netcdf-rust` `v0.13.0` / `09d78c5` baseline) with raw shape-preserving `NC_CHAR` reads and zero C test dependencies.
- Added `rust/netcdf-rust-py` PyO3/NumPy extension (`netcdfrust._netcdfrust_rs`) providing GIL-released `NcFileHandle` opening (`path`, `bytes`, `BytesIO`), metadata inspection, and parallel variable/hyperslab reading.
- Added Python `netcdfrust` package with `NetcdfDataset` (`netcdfrust.open`), `NetcdfRustBackendEntrypoint` / `NetcdfRustBackendArray` lazy `xarray` backend (`engine="netcdf-rust"` and `engine="netcdfrust"`), CLI (`netcdf-rust info`), and typing stubs (`py.typed`).
- Added cross-platform CI, wheel build/publish workflows (`manylinux2014`, macOS, Windows), and `cargo-audit` / `cargo-deny` security workflows.
