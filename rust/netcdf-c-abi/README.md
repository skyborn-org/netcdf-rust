# `netcdf-c-abi`

Optional, workspace-excluded crate exposing a minimal `libnetcdf`-compatible
read-only C-ABI library (`cdylib`, `staticlib`, and `rlib`) backed by pure-Rust
`netcdf-reader`. Default `cargo build`, `cargo test`, and Python wheels are
unaffected.

## Build

```sh
cargo build --release --manifest-path rust/netcdf-c-abi/Cargo.toml
```

Artifacts are written to `rust/netcdf-c-abi/target/release/` as
`libnetcdf_c_abi.{so,dylib,dll}` and `libnetcdf_c_abi.a`.

## Supported Read-Only Subset

- **Lifecycle & format**: `nc_open`, `nc_close`, `nc_inq_format`,
  `nc_inq_format_extended`, `nc_strerror`, `nc_inq_libvers`
- **Schema inquiry**: `nc_inq`, `nc_inq_ndims`, `nc_inq_nvars`, `nc_inq_natts`,
  `nc_inq_unlimdim`, `nc_inq_dim`, `nc_inq_dimid`, `nc_inq_dimname`,
  `nc_inq_dimlen`, `nc_inq_var`, `nc_inq_varid`, `nc_inq_varname`,
  `nc_inq_vartype`, `nc_inq_varndims`, `nc_inq_vardimid`, `nc_inq_varnatts`,
  `nc_inq_att`, `nc_inq_attid`, `nc_inq_attname`, `nc_inq_atttype`,
  `nc_inq_attlen`, `nc_inq_grps`, `nc_inq_grp_ncid`, `nc_inq_var_chunking`,
  `nc_inq_var_deflate`, `nc_inq_var_fill`
- **Typed reads**: `nc_get_var_<t>`, `nc_get_vara_<t>`, `nc_get_vars_<t>`, and
  `nc_get_att_<t>` for `schar`, `uchar`, `short`, `ushort`, `int`, `uint`,
  `longlong`, `ulonglong`, `float`, `double`, `text`, and `string`, plus
  `nc_free_string`.

## Thread Safety

Open handles are stored in an `RwLock`-guarded map of `Arc<OpenFile>`. File
opening and schema indexing happen outside the lock, and every inquiry or read
clones the `Arc` under a brief read lock before releasing it and executing I/O.
Calling `nc_close` on a root `ncid` invalidates that file handle and every
associated subgroup ID.

## Packaging Helpers

- C header subset: `include/netcdf.h`
- `pkg-config` template: `netcdf-rust.pc.in`
- `nc-config` helper: `bin/nc-config` (supports `NETCDF_RUST_PREFIX`,
  `NETCDF_RUST_INCLUDEDIR`, and `NETCDF_RUST_LIBDIR`)

## Limitations

- Read-only (`NC_WRITE` returns `NC_EPERM`).
- Scalar NetCDF-4 string attributes are currently mapped to `NcAttrValue::Chars`
  by `netcdf-reader`, so `nc_inq_atttype` reports `NC_CHAR` for those scalars
  while vector string attributes report `NC_STRING`.
- User-defined types (`VLEN`, `OPAQUE`, `ENUM`, `COMPOUND`, `ARRAY`) are
  reported by `nc_inq_vartype` / `nc_inq_atttype` but cannot be read through
  the typed atomic readers.
