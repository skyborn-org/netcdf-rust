# Architecture

![netcdf-rust architecture](assets/architecture.svg)

`netcdf-rust` separates format models, storage guards, resource planning,
decoders/encoders, file operations, and Python bindings across focused crates:

- **Foundation (`io-guard`, `hdf5-core`, `netcdf-core`, `netcdf-planner`)**:
  advisory locking, snapshot drift checks, unified `SecurityLimits`, codec
  definitions, checksums, and CPU/NUMA/cgroup/RAM probing.
- **Format Engines (`hdf5-reader`, `hdf5-writer`, `netcdf-reader`, `netcdf-writer`)**:
  random-access readers for CDF-1/2/5 and HDF5/NetCDF-4 plus monolithic,
  streaming, and in-place append writers.
- **Operations & Interop (`netcdf-ops`, `netcdf-cdl`, `netcdf-dap`, `netcdf-nczarr`)**:
  lossless concat/subset/convert/rechunk/transpose, corruption scan/recovery,
  I/O telemetry, CDL/NcML dump & compile, and pure-Rust remote/store support.
- **Python Bindings (`netcdf-rust-py`, `src/netcdfrust/`)**:
  GIL-releasing PyO3 extension (`_netcdfrust_rs`) with lazy module resolution so
  `import netcdfrust` does not import NumPy or xarray.

See root `ARCHITECTURE.md` for the full crate list.
