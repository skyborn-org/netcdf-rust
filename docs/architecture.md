# Architecture

![netcdf-rust architecture](assets/architecture.svg)

`netcdf-rust` separates format models, storage guards, resource planning,
decoders/encoders, file operations, and Python bindings across focused crates:

- **Foundation (`io-guard`, `hdf5-core`, `netcdf-core`, `netcdf-parallel`, `netcdf-planner`)**:
  advisory locking, snapshot drift checks, Linux `io_uring` `SolidState` async
  chunk prefetch, centralized type-erased Rayon parallel dispatch, unified
  `SecurityLimits`, codec definitions, checksums, and CPU/NUMA/cgroup/RAM
  probing.
- **Format Engines (`hdf5-reader`, `hdf5-writer`, `netcdf-reader`, `netcdf-writer`)**:
  random-access readers for CDF-1/2/5, HDF5/NetCDF-4, and read-only `HDF4-SD`
  plus monolithic, streaming, deterministic `archival_nc4_classic`, and in-place
  append writers.
- **Operations & Interop (`netcdf-ops`, `netcdf-cdl`, `netcdf-dap`, `netcdf-nczarr`)**:
  lossless concat/subset/convert/rechunk/transpose, chunk-pruning sparse
  extraction, `optimize` advisor, streaming `ensemble-mean`/`ensemble-diff`,
  corruption scan/recovery, I/O telemetry, CDL/NcML dump & compile, and
  pure-Rust remote/store support.
- **Standalone Excluded Crates (`netcdf-c-abi`, `netcdf-wasm`, `fuzz`)**:
  optional `<netcdf.h>` C-ABI bridge, browser HTTP Range WebAssembly inspection
  engine, and `cargo-fuzz` differential harness (excluded from default
  workspace and Python wheels).
- **Python Bindings (`netcdf-rust-py`, `src/netcdfrust/`)**:
  GIL-releasing PyO3 extension (`_netcdfrust_rs`) with lazy module resolution so
  `import netcdfrust` does not import NumPy or xarray, plus `compat` (`netCDF4`
  and `h5py` adapters), `compat_h5netcdf` (including `legacyapi`), `DataTree`
  dispatch in `to_netcdf`, `cflint`, `extract`, `optimize`,
  Arrow/Parquet/DuckDB, DLPack/CUDA chunk-DMA planning, and
  STAC/GeoParquet/Iceberg catalog export.

See root `ARCHITECTURE.md` for the full crate list.
