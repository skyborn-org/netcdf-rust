# Scientific Lossy Floating-Point Codecs (`ZFP` and `SZ3`)

`netcdf-rust` includes pure-Rust, zero-C-dependency implementations of the
HDF Group registered `FILTER_ZFP` (`32013`) and `FILTER_SZ3` (`32024`) filters
for chunked 1D–4D `float32` (`f32`) and `float64` (`f64`) datasets.

## Usage via Python (`to_netcdf` / `to_bytes`)

```python
import numpy as np
import netcdfrust as ncr

data = np.linspace(250.0, 310.0, 64 * 64, dtype=np.float64).reshape(64, 64)
ds = {"dims": {"y": 64, "x": 64}, "vars": {"temp": (("y", "x"), data)}}

# ZFP modes: reversible, accuracy, precision, rate, expert
ncr.to_netcdf(
    ds,
    "out_zfp.nc",
    encoding={
        "temp": {
            "compression": "zfp",
            "zfp_mode": "accuracy",
            "zfp_tolerance": 1e-3,
            "chunksizes": (32, 32),
        }
    },
)

# SZ3 modes: abs, rel, abs_and_rel, abs_or_rel (effective bound == 0 is lossless)
ncr.to_netcdf(
    ds,
    "out_sz3.nc",
    encoding={
        "temp": {
            "compression": "sz3",
            "sz3_mode": "abs_and_rel",
            "sz3_abs_bound": 1e-3,
            "sz3_rel_bound": 1e-4,
            "chunksizes": (32, 32),
        }
    },
)
```

Compact specification strings are also accepted in `encoding[var]["compression"]`
and in `netcdf_ops::resolve_var_filters`:

- `zfp` (defaults to `reversible`, or `precision=<complevel>` if `complevel` is set)
- `zfp:mode=rate,rate=12.0`
- `zfp:mode=precision,precision=16`
- `zfp:mode=accuracy,tolerance=1e-3`
- `zfp:mode=reversible`
- `zfp:mode=expert,minbits=0,maxbits=512,maxprec=32,minexp=-1074`
- `sz3` (defaults to lossless `mode=abs,abs=0.0`)
- `sz3:mode=abs,abs=1e-3`
- `sz3:mode=rel,rel=1e-4`
- `sz3:mode=abs_and_rel,abs=1e-3,rel=1e-4,quant_bins=65536`
- `sz3:mode=abs_or_rel,abs=1e-3,rel=1e-4`

Both codecs require chunked storage with rank `1..=4` and floating-point
element types (`f32` or `f64`). Do not combine them with byte `shuffle` unless
specifically desired, as both codecs already exploit multidimensional numeric
correlation directly.

## `cd_values` Layout

### `FILTER_ZFP` (`32013`, 10 words)

| Index | Field | Values |
|-------|-------|--------|
| `0` | `mode` | `1=rate`, `2=precision`, `3=accuracy`, `4=expert`, `5=reversible` |
| `1` | `zfp_type` | `3=float (f32)`, `4=double (f64)` |
| `2..=5` | mode params | `rate`/`accuracy`: IEEE-754 `f64` LE `[lo, hi]` in `2..=3`; `precision`: `prec` in `2`; `expert`: `minbits, maxbits, maxprec, minexp` |
| `6..=9` | chunk dims | Row-major chunk extents, trailing unused axes set to `0` |

### `FILTER_SZ3` (`32024`, 10 or 11 words)

| Index | Field | Values |
|-------|-------|--------|
| `0` | `eb_mode` | `0=ABS`, `1=REL`, `4=ABS_AND_REL`, `5=ABS_OR_REL` |
| `1` | `elem_type` | `0=float (f32)`, `1=double (f64)` |
| `2..=3` | `abs_bound` | IEEE-754 `f64` LE `[lo, hi]` |
| `4..=5` | `rel_bound` | IEEE-754 `f64` LE `[lo, hi]` |
| `6..=9` | chunk dims | Row-major chunk extents, trailing unused axes set to `0` |
| `10` (optional) | `quant_bin_count` | Even integer in `2..=65536` (omitted when default `65536`) |

## Wire Format and C-Plugin Interoperability Trade-offs

To remain 100% pure Rust with zero external C/C++ libraries, strict
`SecurityLimits` pre-allocation bounds, guaranteed `|x - x_hat| <= bound`
semantics, and exact `NaN`/`±Inf` preservation without corrupting neighboring
elements:

- **`ZFP` (`ZFP1` framing)**: Uses Lindstrom's separable `4^d` lifted orthogonal
  block transform, negabinary integer coding, sequency-order permutation, and
  embedded group-coded bit-planes (with an exact `Z / 2^64 Z` bijective integer
  lifting path for `reversible` mode). Each chunk carries a compact
  self-describing `ZFP1` header plus a 2-bit per-block tag (`zero`, `transform`,
  or `raw` for blocks containing `NaN`/`±Inf`/NetCDF-4 default fill sentinels
  or strict accuracy fallback).
  **Interop note**: Files written with this filter are round-trip compatible
  within `netcdf-rust` (`hdf5-core`/`hdf5-reader`/`hdf5-writer`), but the
  `ZFP1` chunk framing and block tags are **not** bit-for-bit identical to
  LLNL's C `H5Z-ZFP` (`libzfp`) raw bitstream plugin.
- **`SZ3` (`SZ3R` framing)**: Uses a 1D–4D closed-loop Lorenzo predictor,
  linear quantization centered at `quant_bin_count / 2` (bin `0` reserved for
  unpredictable outliers, non-finite IEEE-754 values, and NetCDF-4 default
  fill sentinels `NC_FILL_FLOAT`/`NC_FILL_DOUBLE` so default-padded edge
  chunks never inflate value-range relative bounds; custom finite
  `_FillValue` sentinels are not automatically excluded in `SZ3` `REL` mode),
  byte-shuffled `u16`
  quantization bins, verbatim outlier storage, and the in-repo RFC 8878
  `hdf5-core::zstd` entropy stage (lossless bypass when effective error bound
  is `0`). **Interop note**: `FILTER_SZ3` shares the registered ID (`32024`)
  and error-bound mode semantics, but its self-describing `SZ3R` framing is
  **not** wire-compatible with C++ `libSZ3`'s Huffman/Zstd container format
  (`H5Z-SZ3`).

If cross-library binary interoperability with C `libhdf5` / `hdf5plugin` is
required, prefer lossless codecs (`deflate`, `zstd`, `bzip2`, `blosc`,
`blosc2`, `bitshuffle`, `lz4`, `szip`, `scaleoffset`, `nbit`), which remain
wire-compatible with their reference C implementations.

## Codec Selection Guide

- **`zfp` (`reversible`) / `sz3` (`bound == 0`)**: Exact bit-for-bit lossless
  archival (including `-0.0`, subnormals, and `NaN`/`±Inf` patterns).
- **`zfp` (`accuracy`)**: Strong choice for smooth 2D–4D fields where transform
  energy concentrates tightly and strict `|x - x_hat| <= tol` is required.
- **`zfp` (`rate`)**: Predictable fixed per-block bit budget for storage
  planning or random-access chunk sizing.
- **`sz3` (`abs` / `rel` / `abs_and_rel` / `abs_or_rel`)**: Explicit value-range
  relative or hybrid error bounds with exact outlier handling for sharp jumps,
  masks, and sparse extremes.
- **Security**: Both decoders verify `cd_values`, element width, stream magic,
  version, reserved flags, exact payload length, and `max_output_len` /
  `SecurityLimits` expansion caps with fallible allocations (`try_reserve_exact`)
  before allocating output buffers. Neither module contains `unsafe` code.
