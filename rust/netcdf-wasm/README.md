# `netcdf-wasm`

Pure-Rust, read-only NetCDF-3/Classic (CDF-1/2/5) and NetCDF-4/HDF5 inspection engine compiled for `wasm32-unknown-unknown` over HTTP `Range` requests.

## Design Highlights

- **Zero C dependencies, zero filesystem/socket/thread/mmap usage**: uses `netcdf-core`, `hdf5-reader`, and `netcdf-reader` (`default-features = false, features = ["netcdf4"]`) with custom random-access storage adapters.
- **Untrusted-input hardening by default**: `WasmSecurityConfig::default()` wraps `hdf5_reader::SecurityLimits::untrusted()`, bounding group count/depth, object traversal, attribute counts, string/vlen allocations, filter expansion ratios, and chunk sizes.
- **Explicit HTTP Range chunk budgets (`WasmRangeConfig`)**:
  - `max_range_bytes` (default `4 MiB`): hard ceiling per individual HTTP `Range` request.
  - `max_total_fetch_bytes` (default `64 MiB`): cumulative byte cap across all HTTP `Range` fetches per opened file handle.
  - `speculative_prefetch_bytes` (default `64 KiB`): initial header/tail prefetch window (`0` disables speculative prefetch).
  - `block_size` / `max_cached_blocks`: in-memory cache sizing.
  - `max_read_bytes` / `max_chunk_bytes` / `max_object_header_bytes`: per-slice and per-chunk memory ceilings.
- **Non-blocking browser main-thread replay ABI**: `RemoteNetcdfSession` and the `extern "C"` ABI (`netcdf_wasm_*`) pause cleanly on cache misses (`STATUS_NEED_RANGE`) so the JS wrapper (`js/index.js`) issues async `fetch(url, { headers: { Range } })` without Web Workers or synchronous XHR.

## Browser / TypeScript Usage

```ts
import { openRemote } from "./js/index.js";

const ds = await openRemote("https://example.org/era5_sample.nc", {
  wasmUrl: "./netcdf_wasm.wasm",
  config: {
    max_range_bytes: 2 * 1024 * 1024,
    max_total_fetch_bytes: 32 * 1024 * 1024,
    speculative_prefetch_bytes: 65536,
  },
});

const meta = await ds.summary();
// Native TypedArray preservation (Float32Array, Int16Array, BigInt64Array, Uint8Array for char, string[] for NC_STRING)
const rawLat = await ds.readSlice("lat", [], { raw: true });
// CF decoding (unpacked/masked Float64Array)
const slice = await ds.readSlice("t2m", [
  { kind: "index", index: 0 },
  { kind: "slice", start: 0, end: 180, step: 1 },
  { kind: "slice", start: 0, end: 360, step: 1 },
], { cfDecode: true });

// Header-only CDL export (zero extra HTTP Range requests) & chunk manifest
const cdl = await ds.toCdl({ specialAttrs: true });
const manifest = await ds.chunkManifest("t2m");

console.log(meta.format, rawLat.data, slice.shape, slice.data, slice.stats, cdl, manifest);
ds.close();
```

## Building for `wasm32-unknown-unknown`

```bash
cargo check --manifest-path rust/netcdf-wasm/Cargo.toml --target wasm32-unknown-unknown
cargo build --manifest-path rust/netcdf-wasm/Cargo.toml --target wasm32-unknown-unknown --release
```

## `.wasm` Bundle Size Budget

`Cargo.toml` configures `[profile.release]` with `opt-level = "z"`, `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`, and `strip = "symbols"`. Post-processing with `wasm-opt -Oz` and HTTP `gzip`/`brotli` transfer compression keeps browser payload sizes compact:

| Artifact stage | Target size budget |
| --- | --- |
| Release `.wasm` (`strip = "symbols"`, `panic = "abort"`, `opt-level = "z"`) | <= 1.2 MiB |
| Post-`wasm-opt -Oz` `.wasm` | <= 950 KiB |
| Gzip / Brotli wire transfer (`.wasm.br` / `.wasm.gz`) | <= 420 KiB |

For Classic-only portals that do not require HDF5/DEFLATE/LZ4 decoding, pruning NetCDF-4 filters reduces the compressed transfer footprint further (< 180 KiB target).
