# Benchmarks vs C-Backed Engines

![Median latency comparison between netcdf-rust and netCDF4](assets/benchmarks.svg)

Measured with `benchmarks/bench_vs_c.py` on synthetic deflated NetCDF-4 fixtures
(`seed=42`, `deflate=3`, `shuffle=True`, `chunksizes=(2, 4, 32, 32)` for the 4D
fixture and `8` multi-file parts for `open_mfdataset`).

## Environment

- Platform: Linux x86_64, Python 3.12.13, 52 logical CPUs
- Parameters: `warmup=1`, `repeats=5`, `workers=4`, `mf_count=8`
- Reference stack: `netCDF4` 1.7.4 (`libnetcdf` 4.10.0, `hdf5` 1.14.6),
  `xarray` 2026.2.0, `numpy` 2.4.2
- `netcdf-rust` build: release (`--release`), zero C library linkage
- `h5netcdf` was not installed in the measurement environment; omit `--engines`
  to benchmark all installed engines including `h5netcdf`.

## Results (lower is better)

| Scenario | `netcdf-rust` median (min-max) | `netcdf4` median (min-max) | Ratio (`netcdf4 / netcdf-rust`) |
| --- | ---: | ---: | ---: |
| `cold_metadata_open` | 2.515 ms (2.491-2.802) | 249.102 ms (248.924-249.797) | 99.0x |
| `compressed_4d_slice` | 6.239 ms (4.789-6.450) | 264.969 ms (251.423-265.849) | 42.5x |
| `concurrent_reads` | 42.361 ms (38.730-49.600) | 455.031 ms (411.300-457.846) | 10.7x |
| `open_mfdataset` | 112.939 ms (108.435-195.627) | 311.977 ms (306.481-317.935) | 2.8x |

`cold_metadata_open` and `compressed_4d_slice` reopen the fixture on each
repeat, so `netcdf4` reflects per-open `libnetcdf`/`libhdf5` setup latency plus
global locking while `netcdf-rust` uses lock-free pure-Rust parsing. Note that
`cold_metadata_open` here is a synthetic few-variable Linux microbenchmark (`2`
data variables and `4` coordinate variables with `cache=False`); on
many-variable files (~200 variables) under warm metadata opens, per-variable
header traversal scales with variable/attribute count, so the relative open
ratio narrows compared to this few-variable microbenchmark. Similarly, one-time
first-`Dataset()` process initialization carries fixed startup/import cost,
whereas shared-handle multithreaded reads reuse the open file handle and decode
chunks concurrently without `libhdf5` global mutex serialization.

## Reproducing

```bash
python3 -B benchmarks/bench_vs_c.py \
  --warmup 1 --repeats 5 --workers 4 \
  --json-out bench.json --svg-out docs/assets/benchmarks.svg
```
