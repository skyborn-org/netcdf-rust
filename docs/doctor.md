# Runtime Diagnostics (`doctor`)

Use `netcdfrust.doctor()` or `netcdf-rust doctor` to inspect the active runtime
without importing NumPy or xarray.

```bash
netcdf-rust doctor
netcdf-rust doctor --json
```

```python
import netcdfrust as ncr

with ncr.resource_budget(max_mem="2GiB", num_threads=4, auto_stream="auto"):
    report = ncr.doctor()
```

Reported sections:

- `version` / `python`: package version, Python implementation/version, and GIL state (`gil_enabled`).
- `zero_c_linkage`: inspects `_netcdfrust_rs` shared library dependencies via `ldd` (Linux), `otool -L` (macOS), or pure-Python PE32/PE32+ import-table inspection (`pe_imports`, Windows) to verify zero `libnetcdf`/`libhdf5` linkage (including Windows DLL basenames such as `netcdf.dll`, `hdf5.dll`, `hdf5_hl.dll`, `libnetcdf.dll`, and `libhdf5.dll`).
- `resource_budget`: active `ResourceBudget`, resolved thread override, and relevant environment variables (`NETCDFRUST_*`, `HDF5_USE_FILE_LOCKING`).
- `system`: logical/physical/allocation CPUs, NUMA nodes, total/available RAM, and cgroup memory limit.
- `filters`: registered pure-Rust compression and checksum codecs.
- `xarray_backend`: checks whether `xarray` is installed and whether the `"netcdf-rust"` backend entrypoint is registered via `importlib.metadata`.
- `optional_deps`: installed versions of optional ecosystem packages via metadata lookup only.
