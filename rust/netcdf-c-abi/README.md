# `netcdf-c-abi`

Optional, workspace-excluded crate exposing a minimal `libnetcdf`-compatible
C-ABI library (`cdylib`, `staticlib`, and `rlib`) backed by pure-Rust
`netcdf-reader` and `netcdf-writer`. Default `cargo build`, `cargo test`, and
Python wheels are unaffected.

## Build

```sh
cargo build --release --manifest-path rust/netcdf-c-abi/Cargo.toml
```

Artifacts are written to `rust/netcdf-c-abi/target/release/` as
`libnetcdf_c_abi.{so,dylib,dll}` and `libnetcdf_c_abi.a`.

## Supported Subset

- **Lifecycle & format**: `nc_create`, `nc_open`, `nc_redef`, `nc_enddef`,
  `nc_sync`, `nc_close`, `nc_inq_format`, `nc_inq_format_extended`,
  `nc_strerror`, `nc_inq_libvers`
- **Schema inquiry**: `nc_inq`, `nc_inq_ndims`, `nc_inq_nvars`, `nc_inq_natts`,
  `nc_inq_unlimdim`, `nc_inq_unlimdims`, `nc_inq_dim`, `nc_inq_dimid`,
  `nc_inq_dimids`, `nc_inq_dimname`, `nc_inq_dimname_full`, `nc_inq_dimlen`,
  `nc_inq_var`, `nc_inq_varid`, `nc_inq_varids`, `nc_inq_varname`,
  `nc_inq_varname_full`, `nc_inq_vartype`, `nc_inq_varndims`, `nc_inq_vardimid`,
  `nc_inq_varnatts`, `nc_inq_att`, `nc_inq_attid`, `nc_inq_attname`,
  `nc_inq_attname_full`, `nc_inq_atttype`, `nc_inq_attlen`, `nc_inq_grps`,
  `nc_inq_grp_ncid`, `nc_inq_ncid`, `nc_inq_grpname`, `nc_inq_grpname_len`,
  `nc_inq_grpname_full`, `nc_inq_grp_parent`, `nc_inq_var_chunking`,
  `nc_inq_var_deflate`, `nc_inq_var_zstd`, `nc_inq_var_zstandard`,
  `nc_inq_var_quantize`, `nc_inq_var_fletcher32`, `nc_inq_var_endian`,
  `nc_inq_var_fill`
- **Schema & filter definition**: `nc_def_grp`, `nc_def_dim`, `nc_def_var`,
  `nc_def_var_chunking`, `nc_def_var_deflate`, `nc_def_var_zstd`,
  `nc_def_var_zstandard`, `nc_def_var_quantize`, `nc_def_var_fletcher32`,
  `nc_def_var_endian`, `nc_def_var_fill`
- **User-defined types (NetCDF-4)**: `nc_def_enum`, `nc_insert_enum`,
  `nc_inq_enum`, `nc_inq_enum_member`, `nc_inq_enum_ident`, `nc_def_compound`,
  `nc_insert_compound`, `nc_insert_array_compound`, `nc_inq_compound`,
  `nc_inq_compound_name`, `nc_inq_compound_size`, `nc_inq_compound_nfields`,
  `nc_inq_compound_field`, `nc_inq_compound_fieldname`,
  `nc_inq_compound_fieldindex`, `nc_inq_compound_fieldoffset`,
  `nc_inq_compound_fieldtype`, `nc_inq_compound_fieldndims`,
  `nc_inq_compound_fielddim_sizes`, `nc_def_vlen`, `nc_inq_vlen`, `nc_free_vlen`,
  `nc_free_vlens`, `nc_def_opaque`, `nc_inq_opaque`, `nc_inq_user_type`,
  `nc_inq_type`, `nc_inq_typeids`, `nc_inq_typeid`, `nc_inq_type_equal`
- **Typed & generic untyped reads/writes**: `nc_get_var_<t>`, `nc_get_vara_<t>`,
  `nc_get_vars_<t>`, `nc_get_var1_<t>`, `nc_get_att_<t>`, `nc_put_var_<t>`,
  `nc_put_vara_<t>`, `nc_put_vars_<t>`, `nc_put_var1_<t>`, and `nc_put_att_<t>`
  for `schar`, `uchar`, `short`, `ushort`, `int`, `uint`, `longlong`,
  `ulonglong`, `float`, `double`, `text`, and `string`, plus `nc_free_string`
  and generic untyped `nc_put_var`, `nc_put_vara`, `nc_put_vars`, `nc_put_var1`,
  `nc_get_var`, `nc_get_vara`, `nc_get_vars`, `nc_get_var1`, `nc_put_att`, and
  `nc_get_att` supporting both atomic and user-defined types.
- **Fortran wrapper module**: `fortran/netcdf_rust_nf90.f90` provides a Fortran
  2003 `iso_c_binding` `netcdf_rust_nf90` module (`nf90_open`, `nf90_create`,
  `nf90_close`, `nf90_enddef`, `nf90_redef`, `nf90_def_dim`, `nf90_def_var`,
  `nf90_def_var_deflate`, `nf90_def_var_zstd`, `nf90_def_var_quantize`,
  `nf90_def_var_fletcher32`, `nf90_put_var`, `nf90_get_var`, `nf90_inq_*`,
  `nf90_strerror`) linkable against `libnetcdf_c_abi.{a,so,dylib}`.

## Thread Safety

Open handles are stored in an `RwLock`-guarded map of `OpenHandle`. File
opening, creation, and schema indexing happen outside the lock. Read handles
clone `Arc<OpenFile>` and execute lock-free; write handles clone
`Arc<Mutex<WriteSession>>` and release the global lock before acquiring their
per-file mutex. Calling `nc_close` on a root `ncid` removes the handle (flushing
pending writes atomically via sibling temp file + rename) and invalidates every
associated subgroup ID.

## Packaging Helpers

- C header subset: `include/netcdf.h`
- `pkg-config` template: `netcdf-rust.pc.in`
- `nc-config` helper: `bin/nc-config` (supports `NETCDF_RUST_PREFIX`,
  `NETCDF_RUST_INCLUDEDIR`, and `NETCDF_RUST_LIBDIR`)

## Limitations

- `nc_open` is read-only (`NC_WRITE` returns `NC_EPERM`); use `nc_create` for
  creating and writing new files, then close and re-open with `nc_open` to read
  data back (`nc_get_*` on a live write handle returns `NC_EINDEFINE` or
  `NC_ECANTREAD`).
- Empty NetCDF-4 groups with zero dimensions, variables, and attributes are not
  emitted by `NcFileBuilder`.
- Non-`_FillValue` attributes already flushed to `NcFileBuilder` by an earlier
  `nc_sync` cannot be modified in place (`NC_EPERM`); overwriting attributes
  before the first `nc_sync` / `nc_close` is supported.
- Scalar NetCDF-4 string attributes are currently mapped to `NcAttrValue::Chars`
  by `netcdf-reader`, so `nc_inq_atttype` reports `NC_CHAR` for those scalars
  while vector string attributes report `NC_STRING`.
- User-defined types (`VLEN`, `OPAQUE`, `ENUM`, `COMPOUND`, `ARRAY`) are
  reported by `nc_inq_vartype` / `nc_inq_atttype` but cannot be read or written
  through the typed atomic entrypoints.
