# Fuzzing and Security Limits

## Unified `SecurityLimits`

`hdf5_core::security::SecurityLimits` is embedded in both
`hdf5_reader::OpenOptions` and `netcdf_reader::NcOpenOptions` and enforced
centrally across group traversal, object-header attributes, VLen/string
decoding, external links/files, filter pipelines, and cumulative allocations.

| Field | Default | `untrusted()` | Purpose |
| --- | ---: | ---: | --- |
| `max_groups` | 65,536 | 1,024 | Cap opened/enumerated groups |
| `max_group_depth` | 64 | 16 | Cap nested group traversal depth |
| `max_visited_objects` | 262,144 | 4,096 | Mitigate hard/soft link DAG blow-up |
| `max_attrs_per_object` | 65,536 | 512 | Cap compact and dense attributes per object |
| `max_string_bytes` | 64 MiB | 1 MiB | Cap single decoded string byte size |
| `max_vlen_elements` | 16,777,216 | 65,536 | Cap elements in one VLen sequence |
| `max_external_link_depth` | 16 | 2 | Cap nested external link recursion |
| `max_external_file_opens` | 65,536 | 8 | Cap external file opens per handle tree |
| `max_filter_expansion_ratio` | 10,000 | 64 | Reject zip-bomb ratios per filter stage |
| `max_total_alloc_bytes` | unlimited | 64 MiB | Cumulative allocation ceiling |
| `max_chunk_bytes` | `u64::MAX` | 64 MiB | Cap encoded/decoded single-chunk bytes (defers to reader default when `u64::MAX`) |

Violations return `Error::ResourceLimit` (`ResourceLimitError` in Python)
before oversized buffers are allocated.

## Python and CLI usage

```python
import netcdfrust as nc
import xarray as xr

limits = nc.SecurityLimits.untrusted().replace(
    max_chunk_bytes=8 * 1024 * 1024,
    max_object_header_bytes=1024 * 1024,
)

with nc.open("input.nc", security="untrusted") as ds:
    ...

with xr.open_dataset("input.nc", engine="netcdfrust", security=limits) as ds:
    ...
```

```bash
netcdf-rust info input.nc --untrusted --max-chunk-bytes 8388608
netcdf-rust scan input.nc --untrusted --max-filter-expansion-ratio 32
netcdf-rust copy input.nc -o out.nc --untrusted
```

## Fuzz targets (`fuzz/`)

The standalone `fuzz/` crate is excluded from the workspace and Python wheels.
Targets include `fuzz_hdf5_open_and_read`, `fuzz_netcdf_open_and_read`,
`fuzz_classic_cdf_parse`, `fuzz_hdf5_filters`, `fuzz_nc4_mutated_roundtrip`,
`fuzz_cf_parsers`, and opt-in differential targets `fuzz_diff_libnetcdf` and
`fuzz_stateful_diff_writer` (`--features diff-oracle`).

See `fuzz/README.md` for exact invocation commands and the differential
sanity-check procedure.
