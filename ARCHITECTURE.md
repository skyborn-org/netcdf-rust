# Architecture

`netcdf-rust` is a pure-Rust workspace providing NetCDF-3 (CDF-1/2/5), NetCDF-4 (HDF5), and read-only HDF4-SD I/O without linking `libnetcdf`, `libhdf5`, or `libmfhdf`.

## Crate layering

```text
rust/
  io-guard/         Cross-platform advisory locking, snapshot drift, retry, CacheAdvice, Linux io_uring prefetch
  hdf5-core/        HDF5 format model, checksums, codec registry, VDS model, SecurityLimits
  netcdf-core/      NetCDF format model, types, dimensions, attributes, storage mode enum
  netcdf-parallel/  Centralized type-erased Rayon parallel dispatch and thread-budget helpers
  netcdf-planner/   CPU/NUMA/cgroup/RAM probing, memory budgets, wavefront/rechunk planning
  hdf5-reader/      Random-access HDF5 decoder (B-trees, heaps, filters, VDS, VFDs)
  hdf5-writer/      Monolithic, streaming, archival, and append-in-place HDF5 writer
  netcdf-reader/    Unified CDF-1/2/5 + NetCDF-4 + read-only HDF4-SD reader, CF conventions, diff engine, remote/archive
  netcdf-writer/    Classic/CDF-5/NC4/NC4-Classic/archival_nc4_classic builder, streaming writer, Nc4Appender
  netcdf-cdl/       CDL/NcML/JSON dumper and CDL compiler
  netcdf-dap/       Pure-Rust OPeNDAP/DAP2/DAP4 range transport
  netcdf-nczarr/    NCZarr store and codec support
  netcdf-ops/       Lossless concat/subset/convert/rechunk/transpose, sparse extraction, optimize, ensemble ops, scan/recover, I/O telemetry
  netcdf-rust-py/   PyO3 cdylib (`_netcdfrust_rs`) releasing the GIL for heavy I/O and compute
```

Standalone excluded crates:
- `fuzz/`: `cargo-fuzz` targets including opt-in stateful differential fuzzing against system `libnetcdf`.
- `rust/netcdf-c-abi/`: optional C ABI wrapper, never built in default workspace or wheel jobs.
- `rust/netcdf-wasm/`: optional browser HTTP Range inspection crate targeting `wasm32`, excluded from default workspace and Python wheel builds.

## Storage modes & I/O paths

- `file` / `auto`: safe positional reads (`pread` / `seek_read`) avoiding `SIGBUS` on parallel filesystems.
- `mmap`: read-only memory mapping for immutable local files.
- `block_cache`: positional reads behind a fixed-size LRU block cache.
- `bytes` / `from_owner`: zero-copy in-memory buffers.

## Python package (`src/netcdfrust/`)

Core imports remain lazy so `import netcdfrust`, `netcdfrust.doctor()`, and `netcdf-rust --version` do not import NumPy or xarray. Heavy arrays, xarray stores (`xarray_plugin.py`), multi-file datasets (`mfdataset.py`), and DLPack export (`dlpack.py`) resolve on demand via `__getattr__`.

## Security boundaries

All untrusted file bytes pass through `SecurityLimits` (embedded in `OpenOptions` and `NcOpenOptions`), covering group count/depth, visited objects, attributes per object, string bytes, VLen element count, external link depth/opens, filter expansion ratios, and cumulative allocation bytes. Violations return `Error::ResourceLimit` before oversized allocations occur.

See `docs/assets/architecture.svg` for a visual overview.
