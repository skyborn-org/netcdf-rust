# Changelog

All notable changes to `netcdf-rust` are documented in this file.

## [0.4.1] - 2027-01-02

### Added

- **`DataTree` `to_netcdf` Dispatch & Writable Store Parity (`#500`)**: Added `DataTree` dispatch inside `to_netcdf` and aligned `NetcdfRustWritableDataStore` behavior.
- **`compat_h5netcdf` `legacyapi` & HDF5 Kwargs Mapping (`#497`)**: Subclassed `compat_h5netcdf` for `legacyapi` and mapped `File` HDF5 keyword arguments.
- **`compat` `Variable` Protocol Hooks & CDL Wrappers (`#499`)**: Added `Variable` protocol hooks, metadata helpers, and `Dataset` CDL wrappers in `netcdfrust.compat`.
- **Unified CLI `--json` Flags & Error Contracts (`#516`)**: Standardized `--json` flags, human-readable defaults, and structured JSON error envelopes across the CLI.
- **Portal Navigation, Theme Sync & WCAG 2.2 AA Accessibility (`#511`, `#512`, `#517`)**: Unified portal navigation, theme/contrast sync, `compat_h5netcdf` reference documentation, build-time docs manifest, expanded footer link hit areas with zh-CN ecosystem labels, and desktop scroll-ruler `aria-controls`.

### Performance

- **Batched HDF4 Reads & Strided-Block Scatter (`#513`, `#514`, `#535`)**: Batched intersecting HDF4 chunk and linked-span reads via `read_ranges_into` (gated on zero-copy storage fast paths) and added a dedicated strided-block scatter helper.
- **HDF5 Global Heap Prefetch & Bounded Alloc Accounting (`#515`, `#533`, closes `#525`)**: Added speculative 4 KiB multi-range prefetching for HDF5 global heap collections and fixed `SecurityState` allocation over-charging and leaks via RAII `AllocReservation`.

### Fixed

- **Chunked Streaming for Uncompressed Fixed-Dim `Nc4Editor` Writes (`#522`, `#536`, closes `#526`)**: Unified NetCDF-4 default auto-chunking with `nc4_find_default_chunksizes2` and restored `O(slab)` chunked streaming on uncompressed fixed-dim `Nc4Editor` writes via opt-in `auto_chunk` without overriding explicit `contiguous=True`.
- **`compat_h5netcdf` Legacy Forwarding & HDF5 Kwargs (`#532`, closes `#524`)**: Fixed legacy option forwarding, symmetric `_FillValue` attributes, `compression_opts`/`lzf` validation, `userblock_size`/HDF5 kwargs, and `swmr` reopen handling.
- **`fromcdl` Write Modes, `MaskedArray` `__array__` & Memory `tocdl` (`#534`, closes `#527`)**: Preserved `fromcdl` write modes, `Variable`/`_MFVariable.__array__` mask fidelity, and zero-copy read-only memory `tocdl` via Rust `NcFileHandle.dump_cdl`.
- **`DataTree`, HDF4 Zero-Copy, CLI JSON & Docs Crate Counts (`#535`, closes `#528`)**: Resolved `DataTree` `append_history`/`atomic=False` validation, mapping `unlimited_dims` normalization, live `NetcdfRustWritableDataStore` cache invalidation, HDF4 zero-copy check, CLI `--json` flag collision and `dump` mutex exit code `2`, and stale docs crate counts.

### Changed

- **Shared `netcdf-parallel` Crate & Internal Hygiene (`#492`, `#494`, `#495`, `#496`, `#518`, `#520`, `#521`, `#523`)**: Extracted the shared `netcdf-parallel` workspace crate, centralized the HDF4/NetCDF format registry across Python entrypoints, deduplicated HDF5 reader/writer helpers, forwarded store kwargs through `xarray` entrypoint open methods, added `build_sdist` unpacked rebuild verification and guardrails, and aligned diff-aware contrast routing in `tools/fast_verify.py`.

## [0.4.0] - 2026-12-31

### Added

- **Pure-Rust Read-Only HDF4-SD Engine (`#490`, `#504`)**: Added pure-Rust read-only HDF4 Scientific Data (`HDF4-SD`) format detection, `Vgroup` hierarchy traversal, `CDF0.0` root SDS visibility (verified with bit-exact global and variable attribute parity on NASA CERES `SYN1deg-Day`, `ES4`, and `ES9` datasets), and magic diagnostics, enabled in default PyO3 builds.
- **`compat_h5netcdf` Adapter & Extended Native Write / MFDataset APIs (`#462`–`#464`)**: Added `netcdfrust.compat_h5netcdf` with `h5netcdf`-compatible `xarray` kwargs routing (`engine="netcdf-rust"`); extended native `to_netcdf` with `group`, exclusive `mode="x"`, in-memory `path=None`, and `NC_STRING` appends; and added `MFDataset` indexing, mask setters, and `master_file` parity.
- **Unified Inspection Views, Reference Subsite & Accessibility (`#434`, `#442`, `#443`–`#486`)**: Added unified plain-text and escaped HTML inspection representations, searchable MkDocs Material `/reference/` documentation with static API and CLI extraction, curated CLI/export surfaces (`#433`), and WCAG 2.2 AA contrast, keyboard navigation, and mobile reflow compliance.

### Performance

- **Centralized Type-Erased Rayon Dispatch & Two-Layer ELF/Wheel Guardrails (`#508`)**: Consolidated parallel loops in `hdf5-reader`, `hdf5-writer`, `netcdf-reader`, and `netcdf-nczarr` behind `#[inline(never)]` type-erased boundaries and atomic range claiming, reducing ELF `.text` (`-263,808 B` / `-2.23%`), `.eh_frame` (`-30,672 B` / `-2.44%`), Rayon symbols (`563 -> 237`), and stripped Linux wheel size (`~5.72 MiB`), enforced by static Rayon and zero-rebuild `--elf-profile` CI guardrails (`6.50 MiB` Linux wheel cap).
- **Batched HDF5 Traversal, Coalesced Range Reads & Parallel NCZarr Decoding (`#451`–`#453`, `#481`, `#485`)**: Batched HDF5 B-tree v1/v2 level traversal, Extensible/Fixed Array index reads, raw chunk-span reads, and range callbacks across `RangeRequestStorage`, alongside parallel NCZarr inner-chunk decoding and sharded range coalescing.

### Fixed

- **Unallocated Dimension Scales & Strict Filter / Quantize Validation (`#505`)**: Kept bare NetCDF-4 HDF5 dimension scales unallocated (`.unallocated()`) until coordinate data is written (`-5.08 MiB` on empty scale layouts) and aligned `least_significant_digit`, `netcdf_rust_filters`, `bitshuffle_zstd` `complevel`, and `blosc_*` default `shuffle=False` validation.
- **HDF5/NetCDF Writer, SWMR, Lexical Scoping & Windows `io_guard` (`#418`–`#421`, `#472`, `#474`, `#484`, `#489`, `#507`)**: Backed NetCDF-4 writes with `Nc4Editor`, preserved incremental v1 B-tree copy-on-write updates for SWMR, resolved lexical ancestor `append_dim` and hidden unlimited dimension extents, enforced fail-fast `cftime`/kwargs checks, routed read-only opens via `io_guard` for POSIX/Windows atomic replace safety, and handled `h5py` open errors cleanly in `inspect_hdf5_structure` (`tools/validate_archival_oracle.py`) across legacy `archival-library-matrix` checks.

## [0.3.2] - 2026-12-26

### Added

- **Pure-Rust `FILTER_LZF` (`32000`) & `FILTER_FCIDECOMP` (`32011`) Codecs**: Added pure-Rust `h5py`-compatible `FILTER_LZF` read/write support and bounds-hardened `FILTER_FCIDECOMP` JPEG-LS decoding (`#401`).
- **Bounded-Memory Chunked & Dask Streaming Writes**: Added `StreamingNcWriter`, `compute_cf_packing_params`, `NetcdfRustWritableDataStore`, and `open_writable_store`, streaming Dask arrays, `NC_STRING`/object/`cftime` arrays, and chunked iterables slab-by-slab within `resource_budget` / `max_mem_bytes` in `to_netcdf` and `datatree_to_netcdf` with `BitGroom` `element_offset` parity across `Nc4Editor` (`#402`).
- **`compat.h5py`, C-ABI & WASM Expansion**: Added links/SWMR/userblock/shrink support in `compat.h5py`, UDT/filters/Fortran parity in `netcdf-c-abi`, and TypedArrays/CDL/manifest support in `netcdf-wasm` (`#380`, `#404`).
- **Remote `open_mfdataset` / `open_mfdatatree` & Cloud Lakehouse**: Added remote URL support to `open_mfdataset` and `open_mfdatatree` and closed VirtualiZarr / Zarr v3 cloud integration gaps (`#405`).
- **`SharedChunkCache`, Raw Chunk DMA & GPU Hook**: Added `SharedChunkCache`, raw chunk DMA with GPU decompression hook, and SIMD kernels (`#406`).
- **Windows `PhysicalDrive` Seek-Penalty Fallback**: Added zero-privilege (`dw_desired_access = 0`) `IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS` -> `\\.\PhysicalDrive{N}` fallback and cross-platform pure-Rust `parse_windows_volume_disk_extents` / `aggregate_windows_extent_media` helpers in `io-guard` so external USB HDDs are detected accurately on Windows (`#403`, `#412`).

### Performance

- **Pure-Rust `DeflateProfile` (`balanced` / `fast` / `compact`)**: Exposed `DeflateProfile` across `hdf5-writer`, `netcdf-writer`, `netcdf-ops`, `netcdf-rust-py`, and Python write/compat/DataTree/streaming APIs while preserving user-requested `complevel` in HDF5 `FILTER_DEFLATE` `client_data[0]` metadata. Default `balanced` maps `complevel=1` to `zlib-rs` level 4, beating C `libz` L1 density (`-3.10%` file size with `shuffle=True` at `8.0×` higher throughput on 3D `float32` benchmarks reported in `#413`: `29,114,584 B` / `592.9 ms` vs `30,044,858 B` / `4770.1 ms`) with zero C `libz-sys` dependency and `~5.84 MiB` stripped Linux `x86_64` CI wheel (`#407`, `#413`).
- **`SharedChunkCache`, SIMD & O(1) DLPack Selection**: Added SIMD hot-path kernels and O(1) Rust signed selection normalization in DLPack/PyO3 without enumerating chunk manifests (`#406`, `#411`).

### Fixed

- **HDF5, NCZarr, WASM & C-ABI Hardening**: Resolved `rename_link`/`create_group` collision guards, chunk cache keys, and v1 hyperslab decoding (`#395`); chained `Transpose` shape tracking, sparse range loops, and C-ABI parity (`#396`); NC4 scale mutations, Classic/Nc4Classic contracts, and CDL edge cases (`#397`); `_nc4_non_coord_` resolution and unified `AutoClassic` (`#398`).
- **Compat, UDT, Userblock & Python/DLPack Contracts**: Preserved `Nc4Editor` quantization and aligned UDT/indexing contracts (`#392`, `#393`, `#399`); resolved userblock verification/snapshot, shared dimension resize, filter geometry refresh, UDT fill, and Python/DLPack bugs (`#411`).

## [0.3.1] - 2026-12-24

### Added

- **Windows PE Zero-C Probe & `Dataset` Directory Policy**: Added pure-Python PE32/PE32+ import table inspection (`_read_pe_import_dlls`) to `netcdfrust.doctor()` for zero-C verification on Windows, enforced `Dataset(..., mkdir_parents=False)` consistently across `__init__`/`sync`/`close`, and documented multi-variable open and cold-startup scaling notes in `README.md`, `docs/doctor.md`, `docs/benchmarks.md`, and `docs/index.md` (`#372`, `#374`).

### Performance

- **NetCDF-4 Metadata Open, Cold Startup & Large-File Reads**: Reduced NetCDF-4 metadata open latency (`1.86x–2.12x` faster on wide WRF-style datasets), Python cold startup (`3.15x` faster single-process, `1.76x` faster 8-process cold opens), and large-file read/masked memory overhead (`-103 MiB` RSS on 256 MiB masked slices, `21.9x` lower Python allocation on wide opens) via bounded speculative header peeks (`Storage::supports_speculative_peek`), compact-first attribute checks, cached `is_classic_model`/scan metadata, lazy `Variable._attrs`/`_storage` loading, deferred cold imports (`write`/`remote`/`session`/`inspect`), parallel coalesced chunk-span decoding, and `MaybeUninit` read buffers (`#371`, `#376`).

### Fixed

- **PyArrow Minimum Version & 14.x Capsule Fallback**: Bumped `arrow` and `parquet` optional extras to `pyarrow>=15.0` and added `_record_batch_reader_from_stream` with `_import_from_c_capsule` fallback and actionable `ImportError` diagnostics for `pyarrow` 14.x (`#369`, `#373`).
- **Compat Enum / Compound / Scalar `NC_STRING` Dtypes & Group UDT Registries**: Preserved structured `Enum`, `Compound`, and scalar `NC_STRING` dtypes in `compat.Dataset` and populated `Group.enumtypes`/`cmptypes`/`vltypes` registries without regressing non-UDT wide opens (`#370`, `#375`).

## [0.3.0] - 2026-12-23

### Added

- **Deterministic Archival Profile & CF/ACDD Linter**: Added `archival_nc4_classic` write profile (`ArchivalProfile` / `NcArchivalProfile`, `atomic=True`, `verify_on_close=True`, Superblock v2 + v1 B-tree locks, deterministic layout) (`#351`), CF-1.8–1.13 / ACDD-1.3 archival linter (`netcdfrust.cflint`), `netcdfx validate --archival` (`#357`), `docs/writer_maturity_matrix.md`, and multi-version HDF5/netCDF-c archival oracle matrix (`tools/validate_archival_oracle.py`, `external-oracle.yml`) (`#347`).
- **Sparse Extraction, Optimize Advisor & Ensemble Operators**: Added chunk-pruning `extract_points`, `extract_trajectory`, `extract_mask` (+ streaming `iter_extract_*`, `netcdfx extract`, Arrow/Parquet) and deterministic `optimize_netcdf` / `netcdfx optimize` advisor and repacker (`#325`, `#327`, `#350`), plus `netcdfx watch` live SWMR monitor and O(1)-memory streaming `ensemble-mean` / `ensemble-diff` operators (`#348`).
- **Compat `h5py`, CUDA Chunk-DMA & Lakehouse/WASM**: Added pure-Rust `compat.h5py` adapter and `plan_chunk_dma` / `read_dlpack(..., device="cuda:0")` GPU staging planner (`#344`), `NetcdfCatalog` STAC v1.0 / GeoParquet / Iceberg metadata export and Zarr v3 `ManifestStore` / Icechunk adapters (`#345`), Linux `io_uring` `SolidState` async chunk prefetch (`#342`), standalone `netcdf-wasm` HTTP Range crate (`#343`), and 32 new top-level lazy re-exports in `__init__.py` (`#357`) with synced `docs/atlas.html`.
- **Stateful Differential Fuzzing & Extreme-Scale Stress Suite**: Added `fuzz_stateful_diff_writer` differential fuzzer and `archival_stress` suite covering `>4 GiB` offsets, `>64k` 3-level v1 B-tree splits, and `OCHK` continuations (`#355`).

### Performance

- **Zero-Regression Wheel Shrink (`-525 KiB`)**: Reduced stripped Linux release wheel size to `~5.52 MiB` (`#354`) via Rayon and chunk-visitor de-monomorphization across `hdf5-reader`, `netcdf-reader`, and `netcdf-cdl`.

### Fixed

- Resolved `io-guard` lease enforcement in `open_path_with_profile` (`#356`, `#358`), unallocated dimension-scale layout `Data Size`, non-leaf `OCHK` continuation preservation (`ReplaceSoloOchk`), appended dimension scales (`#346`, `#352`, `#353`), legacy `netcdf-c` quirks across writer/CDL/NCZarr/C-ABI (`#329`, `#335`–`#339`, `#341`), Python/CLI/xarray/dump TTY guard bugs (`#313`, `#340`), HDF5 reverse filter bounds (`#314`), and `netcdf-ops`/NCZarr concat/subset/rechunk/shard validation bugs (`#312`).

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
