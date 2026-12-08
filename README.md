# netcdf-rust

Pure-Rust NetCDF-3 (`CDF-1` / `CDF-2` / `CDF-5`) and NetCDF-4 (HDF5) reader, writer foundation, and zero-lock `xarray` backend for Python — with **no C library runtime dependencies** (`libnetcdf` / `libhdf5` not required).

> Built upon the pure-Rust HDF5/NetCDF codec crates from [`roteiro-gis/netcdf-rust`](https://github.com/roteiro-gis/netcdf-rust) (`v0.13.0`), refactored into a Python + `xarray` extension package under Apache-2.0 following the [`skyborn-org/gribx`](https://github.com/skyborn-org/gribx) architecture.

## Installation

```bash
pip install netcdf-rust
```

## Quick Start

Import the package in Python as `netcdfrust`:

```python
import netcdfrust
import xarray as xr

# 1. Open directly in xarray (lock-free lazy slicing)
ds = xr.open_dataset("era5.nc", engine="netcdf-rust")
# Alias also registered:
# ds = xr.open_dataset("era5.nc", engine="netcdfrust")

t2m_slice = ds["t2m"].isel(time=slice(0, 12)).values

# 2. Lightweight netCDF4-like Python API
with netcdfrust.open("era5.nc") as nc:
    print(nc.file_format, nc.dimensions)
    data = nc["t2m"][0, :, :]
```

## Features (v0.1.0)

- **Zero C dependencies**: Ships self-contained `manylinux2014`, macOS (`arm64` / `x86_64`), and Windows wheels — no `libnetcdf`, `libhdf5`, or `cmake` needed at install or runtime.
- **Format support**: Classic `CDF-1`, 64-bit offset `CDF-2`, 64-bit data `CDF-5`, `NETCDF4`, and `NETCDF4_CLASSIC`.
- **Zero-lock parallel decoding**: Releases the Python GIL and decodes compressed chunks via Rayon without `libhdf5` global mutex serialization.
- **Native `xarray` Lazy Backend**: Registered automatically via `xarray.backends` entrypoints (`engine="netcdf-rust"` / `engine="netcdfrust"`), supporting path, `bytes`, `BytesIO`, groups, negative-step slicing, and CF variable decoding.

## License & Attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
