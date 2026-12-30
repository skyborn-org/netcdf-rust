# netcdf-rust Documentation

`netcdf-rust` is a pure-Rust reader, writer, CLI, and `xarray` backend for
NetCDF-3 (CDF-1/2/5), NetCDF-4 (HDF5), and read-only HDF4 Scientific Data
(`HDF4-SD`) with zero linkage to `libnetcdf`, `libhdf5`, or `libmfhdf`.

## Guides

- [Architecture](architecture.md) ([SVG diagram](assets/architecture.svg))
- [Diagnostics (`doctor`)](doctor.md)
- [Benchmarks vs C-backed engines](benchmarks.md) ([SVG chart](assets/benchmarks.svg))
- [Fuzzing and SecurityLimits](fuzzing.md)
- [External C-oracle validation & parity notes](external-validation.md)
- [Writer compatibility & maturity matrix](writer_maturity_matrix.md)
- [Lossy codecs (`ZFP` & `SZ3`)](lossy-codecs.md)
- [Remote TLS & cloud object-store signing](remote-tls.md)

## Quickstart

```python
import netcdfrust as ncr

# Environment diagnostics (no NumPy or xarray imported)
report = ncr.doctor()

# Pure-Rust write -> repack -> validate (including archival CF/ACDD checks) -> compare
ncr.repack_netcdf("input.nc", "packed.nc", format="nc4", deflate_level=4, shuffle=True)
health = ncr.validate_netcdf("packed.nc")
archival = ncr.validate_archival("packed.nc")
diff = ncr.compare_netcdf("input.nc", "packed.nc", compare_format=False)
```

With `xarray` installed:

```python
import xarray as xr

with xr.open_dataset("packed.nc", engine="netcdf-rust") as ds:
    print(ds)

# Note: xarray restricts Dataset.to_netcdf(..., engine=...) via WRITEABLE_STORES,
# so use netcdfrust.to_netcdf(ds, ...) for pure-Rust writes.
ncr.to_netcdf(ds, "copy.nc", format="NETCDF4")
```
