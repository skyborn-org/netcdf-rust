# Changelog

All notable changes to `netcdf-rust` are documented in this file.

## [0.2.0] - 2026-12-21

### Added

- **Full Pure-Rust Writing & In-Place Editing**: Added NetCDF-3 (`CLASSIC`, `64BIT_OFFSET`, `64BIT_DATA`) and NetCDF-4 (HDF5) creation, appending, VDS/paged allocation, SWMR & Onion VFD writes, HDF5 2.0 >4 GiB chunk support, extended numeric/compound types (`float16`, `bfloat16`, `complex64`, `complex128`), unified `to_netcdf` / `to_bytes` / `datatree_to_netcdf` pipelines, `netCDF4`-compatible `Dataset` write/edit support, and C-ABI write functions (`nc_create`, `nc_def_*`, `nc_put_*`) in `netcdf-c-abi`.
- **14 Built-In Pure-Rust Filter Codecs**: Added pure-Rust RFC 8878 Zstd encoder + decoder (`HDF5`, `Blosc`, `NCZarr`), ZFP (`32013`), SZ3 (`32024`), Blosc / Blosc2, LZ4, BZip2, Bitshuffle, Shuffle, Deflate, Fletcher32, N-Bit, and Scale-Offset, plus a public `FilterRegistry`.
- **Protocols, Operations & Ecosystem Bridges**: Added `netcdf-nczarr` (NCZarr v2 & Zarr v2/v3 with CF-1.13 / GeoZarr parity), `netcdf-dap` (DAP2/DAP4 remote reading), `netcdf-ops` (`cat`, `subset`, `convert`, two-stage bounded `rechunk`, `repack`, `scan`, `recover`, `trace`), `netcdf-cdl` parser/compiler, `netcdfx` top-level alias, zero-dependency Arrow C ABI / DataFrame / Parquet / DLPack v1.0 / VirtualiZarr v2 bridges, SQLite `NetcdfCatalog`, `doctor()` diagnostics, and `open_mfdatatree` + coalesced Dask HLG execution.
- **`ncx` CLI, Blueprint Panel & CF-1.12 Provenance**: Registered `ncx` and `netcdfx` console entrypoints with `ncdump`-style shortcut flags (`-c`, `-k`, `-s`, `-x`, `-v`, `-g`, `-t`, `-ct`, `-p`, `-l`, `-h <file>`), a clean-room pure-stdlib terminal blueprint inspector panel (`ncx <file>` / `ncx info`) with full-panel soft wrapping and color/ASCII fallback, default basename-only UTC CF-1.12 `history` on CLI transforms (`--no-history` opt-out), and opt-in `append_history` / `NETCDFRUST_APPEND_HISTORY=1` for library writes.

### Performance & Memory

- **Low-RSS Streaming Writes**: Eliminated redundant copy stages across Python -> PyO3 -> Rust writers (`4.31x -> 1.31x` / `-99.85%` transient delta on `bytes` writes; `5.32x -> 2.32x` on uncompressed NumPy; `5.47x -> 2.73x` on compressed NumPy), while preserving PEP 703 Python `3.14t` free-threaded safety.
- **Dynamic Medium Probing & Portable Hot Paths**: Added `io-guard` dynamic storage medium detection (fast parallel paths on NVMe/SSD, sequential/bounded protection on HDD/tape) decoupled from single-file I/O, SIMD byteswap + `MaybeUninit` batched decoding, exponential `copy_within` fills, and handle caching (`concat_netcdf` & `NcFile::hdf5_file()`).
- **Compact Dual-Track Wheels**: Kept stripped `[profile.dist]` wheels under `6 MiB` (`~5.57 MiB`) with zero `libnetcdf`/`libhdf5` runtime dependencies.

### Security & Reliability

- **Untrusted Input Hardening**: Added configurable `SecurityLimits` and `SecurityLimits.untrusted()` across Python, xarray, `netcdf-ops` (including `recover_file`), CLI, and remote readers; enforced `unsafe_op_in_unsafe_fn = "deny"` and strict Workspace/C-ABI Clippy/docs gates.

### Fixed

- Completed a full two-stage repository audit resolving boundary, endianness, Zstd/codec framing, classic/HDF5/VDS bounds, Windows lease/path handling, `io_concurrency` caps, GIL detachment, NCZarr 0-D scalars, empty NetCDF-4 subgroups, masked/xarray/compat writes, and error-propagation issues (`#270`–`#304`).

## [0.1.0] - 2026-12-08

### Added

- Initial standalone Python + `xarray` release of `netcdf-rust` (`import netcdfrust`), structured after `skyborn-org/gribx` under Apache-2.0.
- Vendored and adapted pure-Rust `hdf5-core`, `hdf5-reader`, `hdf5-writer`, `netcdf-core`, `netcdf-reader`, and `netcdf-writer` crates (`roteiro-gis/netcdf-rust` `v0.13.0` / `09d78c5` baseline) with raw shape-preserving `NC_CHAR` reads and zero C test dependencies.
- Added `rust/netcdf-rust-py` PyO3/NumPy extension (`netcdfrust._netcdfrust_rs`) providing GIL-released `NcFileHandle` opening (`path`, `bytes`, `BytesIO`), metadata inspection, and parallel variable/hyperslab reading.
- Added Python `netcdfrust` package with `NetcdfDataset` (`netcdfrust.open`), `NetcdfRustBackendEntrypoint` / `NetcdfRustBackendArray` lazy `xarray` backend (`engine="netcdf-rust"` and `engine="netcdfrust"`), CLI (`netcdf-rust info`), and typing stubs (`py.typed`).
- Added cross-platform CI, wheel build/publish workflows (`manylinux2014`, macOS, Windows), and `cargo-audit` / `cargo-deny` security workflows.
