<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/netcdf-rust-wordmark-dark.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/netcdf-rust-wordmark.svg" alt="NETCDF-RUST" height="32" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/netcdf-rust-logo.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/netcdf-rust-logo.svg" alt="netcdf-rust emblem" width="112" height="112" />
  </picture>
</p>

<h1 align="center">netcdf-rust</h1>

<p align="center">
  <strong>Pure-Rust NetCDF-3 (<code>CDF-1</code> / <code>CDF-2</code> / <code>CDF-5</code>) and NetCDF-4 (HDF5) reader, writer, CLI, and <code>xarray</code> backend for Python (<code>import netcdfrust</code>).</strong><br />
  <sub>Zero <code>libnetcdf</code> or <code>libhdf5</code> runtime dependencies, lock-free parallel chunk decoding, 16 built-in codecs, and bit-exact C-oracle parity.</sub>
</p>

<p align="center">
  <a href="https://github.com/skyborn-org/netcdf-rust/actions/workflows/ci.yml"><img src="https://github.com/skyborn-org/netcdf-rust/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/skyborn-org/netcdf-rust/actions/workflows/security.yml"><img src="https://github.com/skyborn-org/netcdf-rust/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/skyborn-org/netcdf-rust/actions/workflows/build-wheels.yml"><img src="https://github.com/skyborn-org/netcdf-rust/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://github.com/skyborn-org/netcdf-rust/actions/workflows/external-oracle.yml"><img src="https://github.com/skyborn-org/netcdf-rust/actions/workflows/external-oracle.yml/badge.svg" alt="External Oracle" /></a>
  <a href="https://netcdf-rust.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-1D4ED8?style=flat-square" alt="docs: Read the Docs" /></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.15_%C2%B7_3.14t-1D4ED8?style=flat-square" alt="Python 3.10–3.15 · 3.14t" />
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-101014?style=flat-square" alt="macOS · Linux · Windows" />
  <img src="https://img.shields.io/badge/C_deps-zero-0E4D92?style=flat-square" alt="Zero C deps" />
  <a href="https://github.com/skyborn-org/netcdf-rust/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://netcdf-rust.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#format-codec-support">Format &amp; Codec Support</a> ·
  <a href="#engine-comparison">Engine Comparison</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#skyborn-ecosystem">Ecosystem</a> ·
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/netcdf-rust-demo.gif" alt="netcdf-rust overview — pure-Rust NetCDF-3/4 decoder, streaming writer, and xarray backend" width="100%" />
</p>
<p align="center">
  <sub><i>26.25 s launch film showcase — <a href="https://github.com/skyborn-org/netcdf-rust/blob/main/docs/assets/netcdf-rust-promo.mp4">watch 1080p60 MP4 with soundtrack</a></i></sub>
</p>

---

<a id="highlights"></a>
## Highlights

- **Zero C runtime dependencies & PEP 561 typed**: Self-contained prebuilt wheels (`~5.99 MiB` `[profile.dist]` wheel) for **Linux (`manylinux2014 x86_64 / aarch64`)**, **macOS (`arm64 / x86_64`)**, and **Windows (`win_amd64`)** across **Python `3.10–3.15` and free-threaded `3.14t`**. Requires only `numpy` and `xarray`, ships `py.typed` and `_netcdfrust_rs.pyi` stubs, and passes zero-C checks via `netcdfrust.doctor()` (`ldd` on Linux, `otool -L` on macOS, pure-Python `pe_imports` on Windows).
- **Lazy imports, lazy payload reads & GIL-free parallel I/O**: `import netcdfrust`, `import netcdfx`, `netcdf-rust --version`, and `netcdfx --version` do not import NumPy or xarray. Opening a file parses metadata headers lazily without pre-reading variable payloads—a file truncated past its metadata headers opens cleanly and raises `OSError` on slice read, enabling `scan_file` / `recover_file` inspection and salvage. Heavy reads release the Python GIL and decode HDF5 chunks concurrently via Rayon without `libhdf5` global mutex serialization, supporting `auto`, `file` (`pread`/`seek_read`), `mmap`, `block_cache`, Linux `io_uring` `SolidState` async chunk prefetch, and zero-copy in-memory `bytes` storage modes.
- **Full format, HDF4-SD, archival profile & pure-Rust codec stack**: Reads and writes Classic `CDF-1`, `CDF-2` (64-bit offset), `CDF-5` (64-bit data), `NETCDF4`, and `NETCDF4_CLASSIC` (including the deterministic `archival_nc4_classic` profile with `atomic=True` and `verify_on_close=True`), plus read-only **HDF4-SD** (with `CDF0.0` Vgroup hierarchy support), with pure-Rust `Deflate` (with `DeflateProfile`: `balanced` default / `fast` / `compact`), `Shuffle`, `Fletcher32`, `Zstd`, `LZ4`, `Blosc1`/`Blosc2`, `Bitshuffle`, `BZip2`, `SZIP`/CCSDS, `N-Bit`, `ScaleOffset`, `LZF` (`32000`), `FCIDECOMP` (`32011`, read-only), `ZFP` (`32013`), and `SZ3` (`32024`) codecs, plus `BitGroom` / `GranularBitRound` / `BitRound` quantization and cloud-optimized paged file-space allocation.
- **Drop-in `xarray`, `DataTree`, `netCDF4`, `h5netcdf` & `h5py` compatibility**: Registers canonical `engine="netcdf-rust"` (compatibility aliases `"netcdfrust"`, `"netcdfx"`) via `xarray.backends` entrypoints alongside `open_mfdataset`, `open_datatree`, `open_mfdatatree` (with optional coalesced Dask HLG fusion), `DataTree` dispatch in `to_netcdf`, a `netCDF4`-style `netcdfrust.compat` API (`Dataset`, `Group`, `MFDataset`, `createCompoundType`, `createEnumType`, `createVLType`, `num2date`/`date2num`, `chartostring`/`stringtoarr`), `netcdfrust.compat_h5netcdf` (including `legacyapi`), and a pure-Rust `netcdfrust.compat_h5py` (also `netcdfrust.compat.h5py`) adapter.
- **Zero-copy Arrow, Parquet/GeoParquet, Polars, DuckDB & DLPack**: Streams bounded-memory Arrow C Stream / C Data capsules (`to_arrow_stream`, `to_arrow_table`), chunk-pruning sparse extraction (`extract_points`, `extract_trajectory`, `extract_mask`), atomic Parquet / GeoParquet exports (`to_parquet`), `polars.DataFrame` ingestion (`to_polars`), zero-copy SQL views (`register_duckdb`), and DLPack v1.0 / PEP 3118 CPU & CUDA chunk-DMA staging (`read_tensor`, `read_dlpack`, `plan_chunk_dma`, `to_dlpack_capsule`).
- **Cloud range reads, VirtualiZarr v2, Kerchunk & Icechunk**: Streams over `http://`, `https://`, `s3://`, `gs://`, `az://`, `obstore`, `fsspec`, and custom `read_range` adapters (`open_remote`, `RemoteRangeConfig`), plus standalone `netcdf-wasm` browser HTTP Range inspection. Extracts metadata-only manifests without reading payloads via `chunk_manifest`, `to_kerchunk_refs`, `scan_manifests_parallel`, `NetcdfRustVirtualiZarrParser`, `to_zarr_manifest_store`, `build_zarr_v3_codecs`, and `commit_to_icechunk`.
- **Transparent compressed streams & archives**: Opens `.nc.gz`, `.nc.zst`, random-access Zstd Seekable Format, ZIP32/ZIP64 (`STORE` / `DEFLATE`), TAR (`USTAR` / `PAX` / `GNU`), and `.tar.gz`/`.tar.zst` archives directly through magic-byte detection with bounded decompression limits.
- **Persistent SQLite/Lakehouse catalog & scoped resource planner**: Opt-in WAL-mode `NetcdfCatalog` (`build`, `update`, `query`, `to_stac_collection`, `to_geoparquet`, `to_iceberg`) keeps read-only data directories clean while `resource_budget(...)` scopes `max_mem`, `num_threads`, `auto_stream`, and planner policies across threads and `asyncio` tasks via `contextvars`.
- **25-command CLI, archival linting & hardened security**: Ships pure-Rust `netcdf-rust` CLI (with `ncx` and `netcdfx` retained as compatibility aliases; commands: `info`, `stats`, `dump`, `gen`, `diff`, `cf-check`, `validate` with `--archival`, `copy`, `repack`, `optimize`, `cat`, `subset`, `convert`, `rechunk`, `extract`, `ensemble-mean`, `ensemble-diff`, `scan`, `recover`, `trace`, `watch`, `export-parquet`, `catalog`, `capabilities`, `doctor`). Untrusted files are gated by unified `SecurityLimits` with `cargo-fuzz` differential targets, CF-1.8–1.13 / ACDD-1.3 archival linting (`netcdfrust.cflint`), and verified C-oracle parity (`175/175` checks, `max_abs = 0.0`, `nan = 0`, `sha256 = 0`).

---

<a id="benchmarks"></a>
## Benchmarks

Measured on multi-file 4D compressed NetCDF-4 datasets (`float32`, `[profile.dist]` stripped release build, Linux `x86_64`, `combine="by_coords"`, `chunks=None`; lower is better):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/benchmarks.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/benchmarks.svg" alt="netcdf-rust vs netCDF4 benchmark comparison" width="100%" />
  </picture>
</p>

| Files & Logical Shape | Payload | `netcdf-rust` | `netCDF4` | Peak RSS (`nr` vs `nc4`) | Speedup | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `N = 8` · `[960, 32, 192, 288]` | `6,480.0 MiB` | **`21.10 s`** | `246.98 s` | `13,932.0` vs `14,228.2 MiB` (`−296.2 MiB`) | **`11.70×`** | `max_abs = 0.0` |
| `N = 4` · `[480, 32, 192, 288]` | `3,240.0 MiB` | **`13.28 s`** | `93.09 s` | `7,140.2` vs `7,068.7 MiB` | **`7.01×`** | `max_abs = 0.0` |
| `N = 2` · `[240, 32, 192, 288]` | `1,620.0 MiB` | **`10.46 s`** | `227.57 s` | `3,741.1` vs `3,597.9 MiB` | **`21.75×`** | `max_abs = 0.0` |
| `N = 1` · `[120, 32, 192, 288]` | `810.0 MiB` | **`9.52 s`** | `122.40 s` | `1,983.2` vs `1,859.0 MiB` | **`12.86×`** | `max_abs = 0.0` |

<sub>Medians across repeated runs for `N = 1, 2, 4` (`N = 8`: single end-to-end run; all `nan_mask_mismatches = 0`). High `netCDF4` variance across `N = 1–4` reflects OS page caching (`N = 4` ran warmer than `N = 1`). Cold single-file CLI startup (`hyperfine`, 5 runs, `142.1 MiB` on-disk 3D NetCDF-4 file, including fresh Python/`xarray` import and plugin discovery): `netcdf-rust` `14.55 ± 1.24 s` (`809.9 MiB` RSS) vs `netCDF4` `13.78 ± 5.50 s` (`740.7 MiB` RSS) — dominated by Python/`xarray` startup rather than I/O decode speed.</sub>

**Release artifact & synthetic microbenchmarks** (see [docs/benchmarks.md](docs/benchmarks.md) for `benchmarks/bench_vs_c.py`):

- **Wheel & linkage (`main`, Linux `x86_64`, `[profile.dist]` stripped)**: `~5.99 MiB` `.whl` (`16` built-in filters including pure-Rust `FILTER_LZF` `32000`, `FILTER_FCIDECOMP` `32011`, `FILTER_ZFP` `32013`, and `FILTER_SZ3` `32024`), zero linked C codec/HDF5/NetCDF libraries (`ldd`: 8 system lines only), `import netcdfrust` `44.9 ms` (`50.9 MiB` RSS, zero eager NumPy/xarray imports), `doctor()` `clean=true`.
- **Oracle parity**: `175/175` cross-engine checks passed (`worst_max_abs = 0`, `nan_mask_mismatches = 0`, `sha256_mismatches = 0`).
- **Synthetic deflated NetCDF-4** (`benchmarks/bench_vs_c.py`, median latency, `workers=4`, `repeats=5`, Linux `x86_64`): `cold_metadata_open` `2.52` vs `249.10 ms` (**`99.0×`**), `compressed_4d_slice` `6.24` vs `264.97 ms` (**`42.5×`**), `concurrent_reads` `42.36` vs `455.03 ms` (**`10.7×`**), `open_mfdataset` `112.94` vs `311.98 ms` (**`2.8×`**). `cold_metadata_open` reflects a synthetic few-variable (`2` data vars, `4` coords) Linux microbenchmark reopening on each iteration; on many-variable warm metadata opens (~200-var files) metadata traversal scales with variable count, and one-time first-`Dataset()` process initialization has fixed startup cost compared with shared-handle multithreaded chunk reads.

---

<a id="quick-start"></a>
## Quick Start

```bash
pip install netcdf-rust

# Optional ecosystem extras (lazy-imported; zero overhead when unused)
pip install "netcdf-rust[arrow]"        # pyarrow
pip install "netcdf-rust[parquet]"      # pyarrow Parquet / GeoParquet writer
pip install "netcdf-rust[polars]"       # polars DataFrame bridge
pip install "netcdf-rust[duckdb]"       # DuckDB zero-copy SQL registration
pip install "netcdf-rust[virtualizarr]" # VirtualiZarr v2 + Zarr v3 ManifestStore
```

### `xarray`, `DataTree` & Writing

```python
import netcdfrust as ncr  # canonical Python package (netcdfx is a compatibility alias)
import xarray as xr

# Drop-in xarray backend (canonical engine="netcdf-rust"; compatibility aliases: "netcdfrust", "netcdfx")
with xr.open_dataset("sample.nc", engine="netcdf-rust") as ds:
    t2m = ds["t2m"].isel(time=slice(0, 12)).load()

# Parallel multi-file open & hierarchical multi-file DataTree (with optional Dask HLG fusion)
mf = ncr.open_mfdataset("runs/model_*.nc", combine="by_coords", parallel=True, chunks="auto")
tree = ncr.open_mfdatatree("runs/swath_*.nc", group_policy="strict", dask_fusion=True, chunks={"time": 4})

# Write atomically with cloud-optimized paged space (1 MiB pages) or incremental append.
# Defaults deflate to `complevel=4` with `deflate_profile="balanced"` (preserving any
# explicit `complevel` in HDF5 filter metadata while tuning pure-Rust `zlib-rs` effort;
# also accepts `"fast"` or `"compact"`).
# Note: xarray restricts `ds.to_netcdf(..., engine=...)` via WRITEABLE_STORES, so
# `xr.Dataset.to_netcdf(..., engine="netcdf-rust")` is blocked by xarray; use
# `netcdfrust.to_netcdf(ds, ...)` (which also auto-creates missing parent directories).
ncr.to_netcdf(
    ds,
    "sample_paged.nc",
    format="NETCDF4",
    cloud_optimized=True,
    file_space_page_size=1024 * 1024,
    encoding={"t2m": {"zlib": True, "complevel": 4, "shuffle": True, "deflate_profile": "balanced"}},
)
raw_bytes = ncr.to_bytes(ds, format="NETCDF3_64BIT_DATA")
```

### `netCDF4`-Compatible API (`Dataset`, UDTs, Quantization & `MFDataset`)

```python
import numpy as np
import netcdfrust as ncr

# `Dataset(path, "w" | "x" | "a")` defaults to `mkdir_parents=False` (matching
# `netCDF4-python`, raising `FileNotFoundError` if the parent directory is missing;
# pass `mkdir_parents=True` to opt in), whereas `netcdfrust.to_netcdf()` creates parents.
with ncr.Dataset("sim.nc", "w", format="NETCDF4") as nc:
    nc.set_fill_off()
    nc.createDimension("time", None)
    nc.createDimension("lat", 180)
    nc.createDimension("lon", 360)

    # User-defined types: Enum, Compound, and VLen
    qc_enum = nc.createEnumType(np.uint8, "qc_flag", {"GOOD": 0, "SUSPECT": 1, "BAD": 2})
    v_qc = nc.createVariable("qc", qc_enum, ("lat", "lon"))

    # Pure-Rust lossy quantization pre-filter (BitRound / BitGroom / GranularBitRound)
    v_t = nc.createVariable(
        "temp",
        "f4",
        ("time", "lat", "lon"),
        zlib=True,
        complevel=4,
        shuffle=True,
        significant_digits=12,
        quantize_mode="bitround",
    )
    v_t[0, :, :] = np.ones((180, 360), dtype=np.float32) * 288.15
    v_qc[:, :] = np.zeros((180, 360), dtype=np.uint8)

with ncr.MFDataset("runs/sim_*.nc") as mf:
    subset = mf["temp"][0:4, ::2, ::2]
```

### Zero-Copy Arrow C Data/Stream & DLPack v1.0

```python
import netcdfrust as ncr

# Bounded-memory Arrow C Stream (__arrow_c_schema__ / __arrow_c_stream__)
stream = ncr.to_arrow_stream(
    "sample.nc",
    variables=["t2m"],
    bbox=(100.0, 20.0, 130.0, 45.0),
    time_range=("2024-01-01", "2024-01-31"),
    max_mem_bytes=256 * 1024 * 1024,
)
table = ncr.to_arrow_table("sample.nc", variables=["t2m"])

# Zero-copy CPU DLPack v1.0 / PEP 3118 tensor export (PyTorch, JAX, NumPy, CuPy)
with ncr.open("sample.nc") as ds:
    tensor = ncr.read_tensor(ds, "t2m", order="C", read_only=True)
    capsule = ncr.to_dlpack_capsule(tensor)
    # Or directly:
    dl_cap = ncr.read_dlpack(ds, "t2m")
```

### Parquet / GeoParquet, Polars & DuckDB

```python
import duckdb
import netcdfrust as ncr

# Streaming atomic Parquet / GeoParquet write (never materializes full table)
report = ncr.to_parquet(
    "sample.nc",
    "sample.parquet",
    variables=["t2m"],
    compression="zstd",
    bbox=(100.0, 20.0, 130.0, 45.0),
)

# Zero-copy Polars DataFrame & DuckDB SQL view across globbed NetCDF archives
df = ncr.to_polars("stations.nc", mode="dsg")
conn = duckdb.connect()
ncr.register_duckdb(conn, "sample", "runs/sample_*.nc", variables=["t2m"])
avg = conn.execute("SELECT lat, AVG(t2m) AS mean_t FROM sample GROUP BY lat").fetchall()
```

### VirtualiZarr v2, Kerchunk, Icechunk & Remote Range Reads

```python
import netcdfrust as ncr

# Metadata-only manifests (zero payload reads) & Kerchunk v1 references
manifests = ncr.chunk_manifest(["day1.nc", "day2.nc"], variables=["t2m"], parallel=True)
kerchunk_refs = ncr.to_kerchunk_refs("day1.nc", url="https://example.org/day1.nc", include_attrs=True)

# VirtualiZarr v2 parser producing a Zarr-v3-backed ManifestStore (HDF5 & Classic CDF-1/2/5)
parser = ncr.NetcdfRustVirtualiZarrParser(variables=["t2m"])
manifest_store = parser("day1.nc")
# vds = virtualizarr.open_virtual_dataset("day1.nc", parser=parser)
# ncr.commit_to_icechunk(vds, icechunk_repo, branch="main")

# Remote HTTP / HTTPS / S3 / GS / Azure / obstore / fsspec range handle
cfg = ncr.RemoteRangeConfig(block_size=1024 * 1024, max_concurrency=8, max_retries=3)
handle = ncr.open_remote("https://example.org/sample.nc", config=cfg)
```

### Resource Budget, Catalog, Operations, Diagnostics & CLI

```python
import netcdfrust as ncr

# Scoped contextvars resource governance + persistent SQLite metadata catalog
with ncr.resource_budget(max_mem="2GiB", num_threads=4, auto_stream="auto"):
    with ncr.NetcdfCatalog("catalog.sqlite") as cat:
        cat.build("runs/")
        files = cat.query(variables=["t2m"], time_start="2024-01-01", time_end="2024-12-31")

    # Transcode/repack -> integrity + CF-1.12 validation -> I/O tracing
    repack = ncr.repack_netcdf("in.nc", "packed.nc", format="nc4", deflate_level=4, shuffle=True)
    health = ncr.validate_netcdf("packed.nc", cf_version="1.12", check_coord_monotonic=True)
    with ncr.trace_io("summary") as tr:
        _ = ncr.open_dataset("packed.nc")

# Runtime diagnostics (zero NumPy/xarray import): linkage, CPU/NUMA/cgroup RAM, filters
diag = ncr.doctor()
```

```bash
# Inspect, dump, compile, diff, and CF-check (ncdump / ncgen / nccopy / nco parity)
# Primary CLI command: `netcdf-rust` (`ncx` and `netcdfx` are retained as compatibility aliases).
netcdf-rust info sample.nc --values
netcdf-rust stats sample.nc -v t2m --json
netcdf-rust dump sample.nc -s -h
netcdf-rust dump sample.nc --print-kind
netcdf-rust gen model.cdl -k netCDF-4 -o model.nc
netcdf-rust diff left.nc right.nc --atol 1e-6 --jobs 4 --stats
netcdf-rust cf-check sample.nc --cf-version 1.12 --format sarif
netcdf-rust validate sample.nc --archival --strict --check-coord-monotonic

# Repack, optimize, concatenate, subset, extract, ensemble ops, scan & recover
netcdf-rust copy in.nc -o out.nc -k nc4 -d 4 -s --fletcher32
netcdf-rust repack in.nc -o packed.nc -k nc4 -c 16,64,64 -d 4 -s --max-mem 256MiB --jobs 4
netcdf-rust optimize in.nc -o optimized.nc --max-mem 256MiB --jobs 4
netcdf-rust cat day1.nc day2.nc -o merged.nc --dim time --max-mem 256MiB --append-history
netcdf-rust subset sample.nc -o sub.nc -v t2m -d time,0,24,1
netcdf-rust extract points sample.nc --points-csv stations.csv -v t2m --max-mem 64MiB -o stations.parquet
netcdf-rust ensemble-mean runs/model_*.nc -o clim.nc --max-mem 64MiB --jobs 4
netcdf-rust ensemble-diff exp.nc ctrl.nc -o anom.nc --max-mem 64MiB --jobs 4
netcdf-rust convert classic.nc -o modern.nc -k nc4 -d 4 -s
netcdf-rust rechunk in.nc -o out.nc -c 1,128,128 --max-mem 1GiB -d 4 -s
netcdf-rust scan suspect.nc --json
netcdf-rust recover damaged.nc -o salvaged.nc --report damage.json
netcdf-rust watch sim_swmr.nc --interval 1.0

# Telemetry, Parquet export, SQLite catalog, capabilities & diagnostics
netcdf-rust trace sample.nc -v t2m --chrome-trace io.jsonl
netcdf-rust export-parquet sample.nc -o sample.parquet --max-mem 256MiB --compression zstd --bbox 100,20,130,45
netcdf-rust catalog build catalog.sqlite runs/ --jobs 4
netcdf-rust catalog query catalog.sqlite -v t2m --time-start 2024-01-01 --time-end 2024-12-31
netcdf-rust capabilities --json
netcdf-rust doctor --json
```

---

<a id="format-codec-support"></a>
## Format & Codec Support Matrix

| Category | Read | Write | Notes |
| :--- | :---: | :---: | :--- |
| **Classic NetCDF-3 (`CDF-1`)** | Yes | Yes | Big-endian contiguous & interleaved unlimited records |
| **64-bit Offset (`CDF-2`)** | Yes | Yes | Large variable offsets (`>2 GiB`) |
| **64-bit Data (`CDF-5`)** | Yes | Yes | 64-bit dimensions, `i8` / `u8` / `u2` / `u4` / `u1` types |
| **NetCDF-4 (`NETCDF4`)** | Yes | Yes | HDF5 superblocks `v0–v3`, hierarchical groups, unlimited dims, append |
| **NetCDF-4 Classic (`NETCDF4_CLASSIC`)** | Yes | Yes | Classic data model on HDF5 storage with compression |
| **HDF4 Scientific Data (`HDF4-SD`)** | Yes | — | Pure-Rust read-only SDS, `Vgroup` hierarchy, & `CDF0.0` attributes |
| **Deflate (ID `1`), Shuffle (ID `2`), Fletcher32 (ID `3`)** | Yes | Yes | Pure-Rust SIMD shuffle & fused fast-path pipelines |
| **SZIP / CCSDS 121.0-B (ID `4`)** | Yes | Yes | Pure-Rust `libaec`-compatible framing (no C `libaec`/`libsz`) |
| **N-Bit (ID `5`) & ScaleOffset (ID `6`)** | Yes | Yes | Packed bitfields, `INT` and `FLOAT_DSCALE` modes |
| **BZip2 (ID `307`)** | Yes | Yes | Pure-Rust codec (no `libbz2`) |
| **Blosc1 (ID `32001`) & Blosc2 (ID `32026`)** | Yes | Yes | `blosclz`, `lz4`, `lz4hc`, `zlib`, `zstd`; shuffle & bitshuffle |
| **LZ4 (ID `32004`)** | Yes | Yes | Framed HDF5 LZ4 (`lz4` feature enabled by default) |
| **Bitshuffle (ID `32008`)** | Yes | Yes | SWAR 8×8 bit shuffle with optional LZ4 block compression |
| **Zstandard (ID `32015`)** | Yes | Yes | Pure-Rust RFC 8878 decoder & encoder with XXH64 checksum |
| **LZF (ID `32000`) & FCIDECOMP (ID `32011`)** | Yes | LZF only | Pure-Rust `h5py` LZF codec and JPEG-LS (`FCIDECOMP`) decoder |
| **Lossy Quantization** | Meta | Yes | `BitGroom`, `GranularBitRound`, `BitRound` (CF-1.12 §8.4 attrs) |
| **HDF5 Virtual Datasets (VDS)** | Yes | Yes | Layout v4 class 3 (`Virtual`), confined external resolution |
| **Paged File-Space Allocation** | Yes | Yes | `H5F_FSPACE_STRATEGY_PAGE` (`cloud_optimized=True`, 1 MiB default) |
| **HDF5 Virtual File Drivers (VFDs)** | Yes | — | Read-only `Family`, `Multi`, `Split`, `Onion` (revisions/diff), `Subfiling` |
| **User-Defined Types (UDTs)** | Yes | Yes | `Compound`, `Enum`, `Opaque`, `VLen`, `Array`, `NC_CHAR`, `NC_STRING` |
| **Compressed Streams & Archives** | Yes | — | `.gz`, `.zst`, Zstd Seekable, ZIP32/ZIP64, TAR, `.tar.gz`/`.tar.zst` |
| **Remote & Store Backends** | Yes | — | `http(s)`, `s3`, `gs`, `az` (via `obstore`/`fsspec`), DAP2/DAP4, NCZarr |

---

<a id="engine-comparison"></a>
## Engine Comparison

| Capability | `netcdf-rust` | `netCDF4` | `h5netcdf` | `scipy.io.netcdf_file` |
| :--- | :---: | :---: | :---: | :---: |
| **Zero C library linkage** | **Yes (pure Rust)** | No (`libnetcdf` + `libhdf5`) | No (`libhdf5`) | Yes |
| **NetCDF-3 (`CDF-1` / `CDF-2` / `CDF-5`)** | **Read & Write** | Read & Write | No | `CDF-1` / `CDF-2` |
| **NetCDF-4 / HDF5 & Classic** | **Read & Write** | Read & Write | Read & Write | No |
| **GIL-free parallel chunk decode** | **Yes (Rayon)** | No (global mutex) | No (global mutex) | No |
| **Free-threaded Python `3.14t` wheels** | **Yes** | Varies | Varies | Pure Python |
| **Built-in Zstd / Blosc1+2 / Bitshuffle / SZIP** | **Yes (bundled)** | Plugin-dependent | Plugin-dependent | No |
| **HDF5 VDS & VFDs (`Family`/`Multi`/`Onion`/`Subfiling`)** | **Yes** | Varies | Partial | No |
| **Zero-copy Arrow C Stream & DLPack v1.0** | **Yes** | No | No | No |
| **VirtualiZarr v2 / Kerchunk / Icechunk manifests** | **Yes** | External | External | No |
| **Built-in 25-command CLI & recovery** | **Yes** | Separate C tools | No | No |
| **Untrusted-input `SecurityLimits` & fuzzing** | **Yes** | C library | C library | No |

---

<a id="documentation"></a>
## Documentation

| Guide | Summary |
| :--- | :--- |
| [Documentation Index](docs/index.md) | Overview and quickstart snippets |
| [Architecture Guide](docs/architecture.md) ([full crate map](ARCHITECTURE.md)) | Layering across 16 Rust crates, storage modes, lazy imports, and security |
| [Benchmarks vs C-Backed Engines](docs/benchmarks.md) | Methodology, environment, and reproducible `benchmarks/bench_vs_c.py` suite |
| [Runtime Diagnostics (`doctor`)](docs/doctor.md) | Zero-C linkage checks, CPU/NUMA/cgroup probes, and environment overrides |
| [External C-Oracle Validation](docs/external-validation.md) | Multi-version archival oracle validation against `libnetcdf`/`libhdf5` and cross-mode parity |
| [Writer Compatibility & Maturity Matrix](docs/writer_maturity_matrix.md) | Archival-ready vs Beta write paths and dual-validation soak protocol |
| [Fuzzing & `SecurityLimits`](docs/fuzzing.md) | Centralized resource bounds and `cargo-fuzz` stateful differential targets |
| [Security Policy](SECURITY.md) | Vulnerability reporting and trust boundaries |
| [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [LLM Context](llms.txt) | Development workflow, release notes, and agent-friendly summary |

---

<a id="architecture"></a>
## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/architecture.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/netcdf-rust/main/docs/assets/architecture.svg" alt="netcdf-rust zero-C architecture across pure-Rust crates and Python package files" width="100%" />
  </picture><br />
  <sub>16 pure-Rust crates (14 workspace + standalone optional <code>netcdf-c-abi</code> &amp; <code>netcdf-wasm</code>) with lazy module resolution and zero C library linkage.</sub>
</p>

---

<a id="skyborn-ecosystem"></a>
## Skyborn Ecosystem

`netcdf-rust` is part of the [Skyborn (`skyborn-org`)](https://github.com/skyborn-org) scientific Python ecosystem. Each package is independently installable without requiring the umbrella `skyborn` package.

| Package / Repo | PyPI (`pip install`) | Python Import | Core Role | Links |
| :--- | :--- | :--- | :--- | :--- |
| **`gribx`** | `gribx` | `import gribx` | Pure-Rust GRIB1/GRIB2 reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/gribx) · [Docs](https://gribx.readthedocs.io/en/latest/) |
| **`netcdf-rust`** | `netcdf-rust` | `import netcdfrust` | Pure-Rust NetCDF-3/4 (HDF5) reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/netcdf-rust) · [Docs](https://netcdf-rust.readthedocs.io/en/latest/) |
| **`regionmaskx`** | `regionmaskx` | `import regionmaskx` | Pure-Rust spatial masking, fractional overlap &amp; zonal reductions | [GitHub](https://github.com/skyborn-org/regionmaskx) · [Docs](https://regionmaskx.readthedocs.io/en/latest/) |
| **`skyborn-plot`** | `skyborn-plot` | `import skybornplot` | Pure-Rust NCL-style vector, streamline, LIC, raster &amp; contour plotting | [GitHub](https://github.com/skyborn-org/skyborn-plot) · [Docs](https://skyborn-plot.readthedocs.io/en/latest/) |
| **`skyborn-tutorials`** | — *(tutorials)* | `skyborn_tutorials` | Executed end-to-end notebooks &amp; offline synthetic scientific workflows | [GitHub](https://github.com/skyborn-org/skyborn-tutorials) |

---

<a id="license"></a>
## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
