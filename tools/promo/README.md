# netcdf-rust Promo Film & Demo GIF Pipeline

Reproducible, zero-npm cinema pipeline generating:

- `docs/assets/netcdf-rust-promo.mp4` (`1920×1080`, 60 fps H.264 + AAC)
- `docs/assets/netcdf-rust-demo.gif` (`1024×576`, 20 fps direct 128-color palette)
- `docs/assets/netcdf-rust-promo-poster.jpg` (`1920×1080`, hero poster frame)

using headless Google Chrome CDP, Node.js, Python 3 stdlib, and `ffmpeg`.

## Files

- `scene.html`: Deterministic `1920×1080` beat-locked Canvas2D motion-graphics engine (`128 BPM`, 14 bars = `26.25 s`, sub-frame motion blur, film grain, light/dark architectural plates, isometric cobalt data-cube, and rewind loop bookends). Open directly in any browser for interactive scrubbing (`Space`, `←`/`→`, `[`/`]`, `?t=12.5`).
- `gen_audio.py`: Pure Python 3 stdlib `48 kHz` stereo `128 BPM` electronic soundtrack and SFX generator locked to the exact visual beat grid.
- `render.mjs`: Headless Chrome CDP controller piping lossless PNG frames to `ffmpeg` (`--stills`, `--gif-only`, `--mp4-only`, or full export + poster `.jpg`).

## Scene Plates (128 BPM · 14 Bars = 26.25 s)

| Plate | Time | Theme | Focus |
| :--- | :--- | :--- | :--- |
| 1. Open | `0.00–3.75 s` | Ocean Obsidian | Crop-mark bookend, cobalt data-cube ignition, `netcdf-rust` / `import netcdfx` & core specs (`~5.61 MiB` wheel, `Zero C deps`, `Python 3.10–3.15 · 3.14t`) |
| 2. Legacy | `3.75–7.50 s` | Bone Paper | Legacy C-stack bottleneck (`libnetcdf` + `libhdf5` mutex lock), red `C DEPS` / `HDF5 LOCK` / `246.98 s` stamps & cobalt-cyan diagonal cut |
| 3. Parallel & Storage | `7.50–11.25 s` | Ocean Obsidian | Lock-free Rayon parallel chunk decoding & cross-platform `StorageMedium` probing (`SolidState` fast path vs `Rotational` HDD & `TapeOrOffline` / HSM sequential protection) |
| 4. 14 Codecs | `11.25–15.00 s` | Bone Paper | 14 pure-Rust codecs & bit-exact transform pipeline (`FILTER_ZFP 32013`, `FILTER_SZ3 32024`, `Zstd`, `zlib-rs`, `LZ4`, `Blosc1/2`, `SZIP`, `float16`/`bfloat16`) |
| 5. Write & Guard | `15.00–18.75 s` | Ocean Obsidian | Unified streaming `to_netcdf` + `SWMR` + `Onion VFD` + `DataTree` + `SecurityLimits.untrusted()` |
| 6. Climax | `18.75–22.50 s` | Bone → Obsidian | `6,480 MiB` wall-clock benchmark (`246.98 s` vs `21.10 s`) + kinetic **`11.7×–21.8×`** speedup & **`175/175`** oracle bit-exact parity (`max_abs = 0.0`, `nan = 0`, `sha256 = 0`) |
| 7. Ecosystem | `22.50–24.375 s` | Obsidian ↔ Bone | 4-beat rapid cards: Cloud Range + TLS (`http/s3/gs/az`), `VirtualiZarr v2` / `Kerchunk` / `Icechunk` / `NCZarr` / `OPeNDAP`, Zero-copy `Arrow` / `Parquet` / `Polars` / `DuckDB` / `DLPack`, and `20` CLI subcommands |
| 8. Bookend | `24.375–26.25 s` | Ocean Obsidian | High-speed reverse collapse back into Frame 0 crop-marks & emblem (`pip install netcdf-rust` · `import netcdfx`) |

## Reproduce

```sh
export PYTHONDONTWRITEBYTECODE=1
export NETCDF_RUST_PROMO_TMP="${TMPDIR:-/tmp}/netcdf-rust-promo"

python3 -B tools/promo/gen_audio.py --out "$NETCDF_RUST_PROMO_TMP/bgm.wav"
node tools/promo/render.mjs --stills
node tools/promo/render.mjs
```
