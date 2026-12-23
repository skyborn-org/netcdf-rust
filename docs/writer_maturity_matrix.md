# Writer Compatibility & Maturity Matrix

`netcdf-rust` implements pure-Rust readers and writers across NetCDF-3
(CDF-1/2/5), NetCDF-4 (HDF5), and NCZarr with zero C/C++ linkage to
`libnetcdf` or `libhdf5`. Because institutional archival ingestion (CMIP,
WCRP, NOAA/NCEI, Copernicus) imposes stricter cross-library and long-term
structural guarantees than scratch analytics, this document distinguishes
**Archival-Ready** write paths from **Beta / Experimental** paths and specifies
the dual-validation soak protocol recommended before retiring a `netcdf-c`
write fallback.

## Maturity Matrix

| Write Path / Mode | Tier | Format & Features | Multi-Version Oracle Status | Archival Guidance |
| --- | --- | --- | --- | --- |
| **NetCDF-3 Classic (`NETCDF3_CLASSIC` / CDF-1)** | **Archival-Ready** | One-shot `to_netcdf(..., format="NETCDF3_CLASSIC")` and `StreamingNetcdfWriter` (`NcWriteOptions::classic()`) | Validated across `netcdf-c 4.4 / 4.7 / 4.9`, `ncdump`, `nccopy`, `CDO`, `NCO`, and Fortran `nf90_open` | Recommended for maximum multi-decade portability when schema fits CDF-1 limits |
| **NetCDF-3 64-bit Offset (`NETCDF3_64BIT_OFFSET` / CDF-2)** | **Archival-Ready** | One-shot & streaming CDF-2 (>2 GiB offsets) | Validated against `netcdf-c`, `ncdump`, `nccopy`, `CDO`, `NCO`, and Fortran `nf90_open` | Recommended for >2 GiB classic-model datasets |
| **NetCDF-3 64-bit Data (`NETCDF3_64BIT_DATA` / CDF-5)** | **Archival-Ready** | One-shot & streaming CDF-5 (`u8`/`u16`/`u32`/`i64`/`u64`, >4 GiB dims) | Validated against `netcdf-c >= 4.4`, `ncdump`, `nccopy`, `NCO`, and Fortran `nf90_open` | Recommended when classic model needs 64-bit dims/unsigned integers |
| **NetCDF-4 Classic Model (`NETCDF4_CLASSIC` one-shot)** | **Archival-Ready** | Root group only, classic types, no `NC_STRING` attrs, `DIMENSION_LIST` <-> `REFERENCE_LIST`, `_NCProperties`, `_Netcdf4Dimid`, `_Netcdf4Coordinates`, creation-order tracking, `deflate` + `shuffle` + `fletcher32` | Validated across ABI-paired `HDF5 1.8 / 1.10 / 1.12 / 1.14` and `netcdf-c 4.4 / 4.7 / 4.9` oracle legs (`h5stat`, `h5debug`, `h5repack`, `h5dump`, `ncdump`, `nccopy`, `CDO`, `NCO`, `nf90_open`) | Preferred HDF5-backed archival target for compressed CMIP/CF datasets |
| **NetCDF-4 (`NETCDF4` one-shot & `StreamingNetcdfWriter`)** | **Archival-Ready** (core lossless codecs) | Groups, `NC_STRING`, chunked/contiguous layouts, `deflate`, `shuffle`, `fletcher32`, `FillTime::IfSet`/`Always`/`Never`, exact `eof_address` | Validated against `HDF5 1.10 / 1.12 / 1.14`, `netcdf-c 4.7 / 4.9`, `h5stat`, `h5repack`, `ncdump`, `h5py`, `netCDF4-python`, and `xarray` | Use standard lossless `deflate`/`shuffle`/`fletcher32` for external archival; avoid experimental codecs |
| **In-place NetCDF-4 / HDF5 Mutations (`Nc4Appender`, `Nc4Editor`, `Hdf5Appender`)** | **Beta** | Reopen-and-append, `write_region`, `add_variable`, `rename_*`, `delete_attribute`, free-space reclamation | Single-pass lifecycles pass `external_validation` | Suitable for staging pipelines; repack to one-shot `NETCDF4_CLASSIC` or `NETCDF4` before permanent archival ingest |
| **In-place Classic Mutations (`ClassicFileEditor`, `Compat` `"a"`/`"r+"`)** | **Beta** | Record extension and header-rewrite renames | Covered by classic lifecycle unit & parity tests | Verify with `validate_archival` + `compare_netcdf` after structural edits |
| **SWMR Writes (`Nc4SwmrWriter`, `Hdf5SwmrWriter`)** | **Beta / Experimental** | HDF5 superblock v3 SWMR live flush | Validated on `HDF5 1.10+` | Incompatible with `HDF5 1.8`; exit SWMR cleanly and repack/re-validate before archival freeze |
| **Onion Revisioned VFD (`Nc4OnionWriter`, `OnionWriter`)** | **Experimental** | Append-only page-mapped revision logs | Self-validated & HDF5-spec verified | Not supported by legacy `HDF5 1.8–1.12` readers; materialize a flat snapshot for distribution |
| **Virtual Datasets (`VDS` / `create_virtual_variable`)** | **Experimental** | HDF5 1.10+ external-source virtual mapping | Verified against `libhdf5 >= 1.10` | External relative paths break standalone archival packages; materialize before distribution |
| **Pure-Rust Lossy Codecs (`ZFP1`, `SZ3R`)** | **Experimental** | Registered filter IDs `32013` / `32024` with pure-Rust framing | Exact round-trip & error-bound parity within `netcdf-rust` | Not wire-compatible with C `H5Z-ZFP` / `H5Z-SZ3`; see [Lossy Codecs](lossy-codecs.md) |
| **NCZarr v2/v3 Writes (`NczarrWriterHandle`)** | **Beta** | Directory/object-store Zarr-backed NetCDF groups | Cross-checked against Zarr/xarray specs | Cloud analytics format; outside single-file POSIX archival scope |

## Dual-Validation Soak Checks (Decommissioning `netcdf-c` Fallback)

Before retiring an existing `netcdf-c` / `netCDF4-python` write fallback in a
production pipeline, run a dual-validation soak across representative outputs:

1. **Combined Pure-Rust Archival Gate**:
   Run `netcdfrust.cflint.validate_archival(path)` (combines `scan_file`
   decompression/checksum verification, HDF5 superblock/scale hygiene, CF-1.8–1.13
   semantic checks, and ACDD-1.3 completeness). Require `report.exit_code == 0`.
2. **External C-Oracle & Ecosystem Parity**:
   Run `tools/validate_archival_oracle.py <artifact_dir> --fail-on-warning`
   to confirm zero warnings or non-zero exits across `h5stat`, `h5debug`,
   `h5repack`, `h5dump`, `ncdump`, `nccopy`, `CDO`, `NCO` (`ncks`), and Fortran
   `nf90_open`.
3. **Numerical Parity Against Reference Writer**:
   Compare candidate outputs against the legacy `netcdf-c` reference output with
   `netcdfrust.compare_netcdf(candidate, reference, equal_nan=True, rtol=1e-11, atol=1e-12)`
   (or `atol=0, rtol=0` for bit-exact integer/uncompressed float outputs).
4. **Repack Normalization for Beta Paths**:
   Any dataset produced via incremental mutation (`Nc4Appender`/`Nc4Editor`),
   `SWMR`, `Onion`, or `VDS` should be normalized to a clean one-shot
   `NETCDF4_CLASSIC` or `NETCDF3_CLASSIC` artifact (`ncr.repack_netcdf` or
   `h5repack` / `nccopy`) and pass Steps 1–3 prior to long-term archival commit.
