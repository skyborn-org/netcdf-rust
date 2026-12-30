/*
 * Minimal libnetcdf-compatible C header for netcdf-rust (netcdf-c-abi).
 *
 * Exposes read, inquiry, file-creation, schema-definition, and write APIs
 * for Classic (CDF-1/2/5) and NetCDF-4 files.
 * All status codes, type IDs, format constants, and function signatures
 * match standard Unidata <netcdf.h>.
 */

#ifndef NETCDF_RUST_C_ABI_H
#define NETCDF_RUST_C_ABI_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* NetCDF data type identifier */
typedef int nc_type;

/* Atomic & user-defined type codes */
#define NC_NAT       0
#define NC_BYTE      1
#define NC_CHAR      2
#define NC_SHORT     3
#define NC_INT       4
#define NC_LONG      NC_INT
#define NC_FLOAT     5
#define NC_DOUBLE    6
#define NC_UBYTE     7
#define NC_USHORT    8
#define NC_UINT      9
#define NC_INT64     10
#define NC_UINT64    11
#define NC_STRING    12
#define NC_VLEN      13
#define NC_OPAQUE    14
#define NC_ENUM      15
#define NC_COMPOUND  16
#define NC_FIRSTUSERTYPEID 32

/* Special selectors and limits */
#define NC_GLOBAL    (-1)
#define NC_UNLIMITED 0L
#define NC_MAX_NAME  256

/* Open and creation mode flags */
#define NC_NOWRITE       0x0000
#define NC_WRITE         0x0001
#define NC_CLOBBER       0x0000
#define NC_NOCLOBBER     0x0004
#define NC_64BIT_DATA    0x0020
#define NC_CLASSIC_MODEL 0x0100
#define NC_64BIT_OFFSET  0x0200
#define NC_NETCDF4       0x1000

/* Format constants (nc_inq_format) */
#define NC_FORMAT_CLASSIC         1
#define NC_FORMAT_64BIT_OFFSET    2
#define NC_FORMAT_NETCDF4         3
#define NC_FORMAT_NETCDF4_CLASSIC 4
#define NC_FORMAT_64BIT_DATA      5

/* Extended format constants (nc_inq_format_extended) */
#define NC_FORMATX_NC3     1
#define NC_FORMATX_NC_HDF5 2
#define NC_FORMATX_NC_HDF4 3

/* Storage layout constants (nc_inq_var_chunking) */
#define NC_CHUNKED    0
#define NC_CONTIGUOUS 1
#define NC_COMPACT    2

/* Fill mode constants (nc_inq_var_fill) */
#define NC_FILL   0
#define NC_NOFILL 0x100

/* Checksum constants (nc_def_var_fletcher32) */
#define NC_NOCHECKSUM 0
#define NC_FLETCHER32 1

/* Endianness constants (nc_def_var_endian) */
#define NC_ENDIAN_NATIVE 0
#define NC_ENDIAN_LITTLE 1
#define NC_ENDIAN_BIG    2

/* Quantization constants (nc_def_var_quantize) */
#define NC_NOQUANTIZE          0
#define NC_QUANTIZE_BITGROOM   1
#define NC_QUANTIZE_GRANULARBR 2
#define NC_QUANTIZE_BITROUND   3

#define NC_QUANTIZE_MAX_FLOAT_NSD  7
#define NC_QUANTIZE_MAX_FLOAT_NSB  23
#define NC_QUANTIZE_MAX_DOUBLE_NSD 15
#define NC_QUANTIZE_MAX_DOUBLE_NSB 52

/* Variable-length data element descriptor */
typedef struct {
    size_t len;
    void *p;
} nc_vlen_t;

#define NC_COMPOUND_OFFSET(S, M) (offsetof(S, M))

/* Standard status codes */
#define NC_NOERR        0
#define NC_EBADID       (-33)
#define NC_EEXIST       (-35)
#define NC_EINVAL       (-36)
#define NC_EPERM        (-37)
#define NC_ENOTINDEFINE (-38)
#define NC_EINDEFINE    (-39)
#define NC_EINVALCOORDS (-40)
#define NC_ENAMEINUSE   (-42)
#define NC_ENOTATT      (-43)
#define NC_EBADTYPE     (-45)
#define NC_EBADDIM      (-46)
#define NC_ENOTVAR      (-49)
#define NC_EGLOBAL      (-50)
#define NC_ENOTNC       (-51)
#define NC_ESTS         (-52)
#define NC_EMAXNAME     (-53)
#define NC_EUNLIMIT     (-54)
#define NC_ECHAR        (-56)
#define NC_EEDGE        (-57)
#define NC_ESTRIDE      (-58)
#define NC_ERANGE       (-60)
#define NC_ENOMEM       (-61)
#define NC_EDIMSIZE     (-63)
#define NC_EIO          (-68)
#define NC_EHDFERR      (-101)
#define NC_ECANTREAD    (-102)
#define NC_ECANTWRITE   (-103)
#define NC_ECANTCREATE  (-104)
#define NC_ENOTNC4      (-111)
#define NC_EBADGRPID    (-116)
#define NC_ENOGRP       (-125)
#define NC_EVARMETA     (-108)
#define NC_EFILTER      (-132)
#define NC_ENOFILTER    (-136)

/* File lifecycle & format inquiry */
int nc_create(const char *path, int cmode, int *ncidp);
int nc_open(const char *path, int mode, int *ncidp);
int nc_redef(int ncid);
int nc_enddef(int ncid);
int nc_sync(int ncid);
int nc_close(int ncid);
int nc_inq_format(int ncid, int *formatp);
int nc_inq_format_extended(int ncid, int *format_modep, int *modep);
const char *nc_strerror(int ncerr);
const char *nc_inq_libvers(void);

/* Group, dimension, variable, and attribute inquiry */
int nc_inq(int ncid, int *ndimsp, int *nvarsp, int *ngattsp, int *unlimdimidp);
int nc_inq_ndims(int ncid, int *ndimsp);
int nc_inq_nvars(int ncid, int *nvarsp);
int nc_inq_natts(int ncid, int *ngattsp);
int nc_inq_unlimdim(int ncid, int *unlimdimidp);

int nc_inq_dim(int ncid, int dimid, char *name, size_t *lenp);
int nc_inq_dimid(int ncid, const char *name, int *idp);
int nc_inq_dimname(int ncid, int dimid, char *name);
int nc_inq_dimname_full(int ncid, int dimid, size_t buf_len, char *name, size_t *full_lenp);
int nc_inq_dimlen(int ncid, int dimid, size_t *lenp);

int nc_inq_var(int ncid, int varid, char *name, nc_type *xtypep,
               int *ndimsp, int *dimidsp, int *nattsp);
int nc_inq_varid(int ncid, const char *name, int *varidp);
int nc_inq_varname(int ncid, int varid, char *name);
int nc_inq_varname_full(int ncid, int varid, size_t buf_len, char *name, size_t *full_lenp);
int nc_inq_vartype(int ncid, int varid, nc_type *xtypep);
int nc_inq_varndims(int ncid, int varid, int *ndimsp);
int nc_inq_vardimid(int ncid, int varid, int *dimidsp);
int nc_inq_varnatts(int ncid, int varid, int *nattsp);

int nc_inq_att(int ncid, int varid, const char *name, nc_type *xtypep, size_t *lenp);
int nc_inq_attid(int ncid, int varid, const char *name, int *idp);
int nc_inq_attname(int ncid, int varid, int attnum, char *name);
int nc_inq_attname_full(int ncid, int varid, int attnum, size_t buf_len, char *name, size_t *full_lenp);
int nc_inq_atttype(int ncid, int varid, const char *name, nc_type *xtypep);
int nc_inq_attlen(int ncid, int varid, const char *name, size_t *lenp);

int nc_inq_grps(int ncid, int *numgrps, int *ncids);
int nc_inq_grp_ncid(int ncid, const char *grp_name, int *grp_ncid);
int nc_inq_ncid(int ncid, const char *name, int *grp_ncid);
int nc_inq_grpname(int ncid, char *name);
int nc_inq_grpname_full(int ncid, size_t *lenp, char *full_name);
int nc_inq_grpname_len(int ncid, size_t *lenp);
int nc_inq_grp_parent(int ncid, int *parent_ncid);
int nc_inq_dimids(int ncid, int *ndims, int *dimids, int include_parents);
int nc_inq_varids(int ncid, int *nvars, int *varids);
int nc_inq_unlimdims(int ncid, int *nunlimdimsp, int *unlimdimidsp);

int nc_inq_var_chunking(int ncid, int varid, int *storagep, size_t *chunksizesp);
int nc_inq_var_deflate(int ncid, int varid, int *shufflep, int *deflatep, int *deflate_levelp);
int nc_inq_var_zstd(int ncid, int varid, int *hasfilterp, int *levelp);
int nc_inq_var_zstandard(int ncid, int varid, int *hasfilterp, int *levelp);
int nc_inq_var_quantize(int ncid, int varid, int *quantize_modep, int *nsdp);
int nc_inq_var_fletcher32(int ncid, int varid, int *fletcher32p);
int nc_inq_var_endian(int ncid, int varid, int *endianp);
int nc_inq_var_fill(int ncid, int varid, int *no_fillp, void *fill_valuep);

/* Schema definition */
int nc_def_grp(int parent_ncid, const char *name, int *new_ncid);
int nc_def_dim(int ncid, const char *name, size_t len, int *idp);
int nc_def_var(int ncid, const char *name, nc_type xtype, int ndims,
               const int *dimidsp, int *varidp);
int nc_def_var_chunking(int ncid, int varid, int storage, const size_t *chunksizesp);
int nc_def_var_deflate(int ncid, int varid, int shuffle, int deflate, int deflate_level);
int nc_def_var_zstd(int ncid, int varid, int level);
int nc_def_var_zstandard(int ncid, int varid, int level);
int nc_def_var_quantize(int ncid, int varid, int quantize_mode, int nsd);
int nc_def_var_fletcher32(int ncid, int varid, int fletcher32);
int nc_def_var_endian(int ncid, int varid, int endian);
int nc_def_var_fill(int ncid, int varid, int no_fill, const void *fill_value);

/* User-defined type definition & inquiry (NetCDF-4) */
int nc_inq_type(int ncid, nc_type xtype, char *name, size_t *size);
int nc_inq_typeids(int ncid, int *ntypes, int *typeids);
int nc_inq_typeid(int ncid, const char *name, nc_type *typeidp);
int nc_inq_type_equal(int ncid1, nc_type typeid1, int ncid2, nc_type typeid2, int *equal);
int nc_inq_user_type(int ncid, nc_type xtype, char *name, size_t *size,
                     nc_type *base_nc_typep, size_t *nfieldsp, int *classp);

int nc_def_enum(int ncid, nc_type base_typeid, const char *name, nc_type *typeidp);
int nc_insert_enum(int ncid, nc_type xtype, const char *name, const void *value);
int nc_inq_enum(int ncid, nc_type xtype, char *name, nc_type *base_nc_typep,
                size_t *base_sizep, size_t *num_membersp);
int nc_inq_enum_member(int ncid, nc_type xtype, int idx, char *name, void *value);
int nc_inq_enum_ident(int ncid, nc_type xtype, long long value, char *identifier);

int nc_def_compound(int ncid, size_t size, const char *name, nc_type *typeidp);
int nc_insert_compound(int ncid, nc_type xtype, const char *name,
                       size_t offset, nc_type field_typeid);
int nc_insert_array_compound(int ncid, nc_type xtype, const char *name,
                             size_t offset, nc_type field_typeid,
                             int ndims, const int *dim_sizes);
int nc_inq_compound(int ncid, nc_type xtype, char *name, size_t *sizep, size_t *nfieldsp);
int nc_inq_compound_name(int ncid, nc_type xtype, char *name);
int nc_inq_compound_size(int ncid, nc_type xtype, size_t *sizep);
int nc_inq_compound_nfields(int ncid, nc_type xtype, size_t *nfieldsp);
int nc_inq_compound_field(int ncid, nc_type xtype, int fieldid, char *name,
                          size_t *offsetp, nc_type *field_typeidp, int *ndimsp,
                          int *dim_sizesp);
int nc_inq_compound_fieldname(int ncid, nc_type xtype, int fieldid, char *name);
int nc_inq_compound_fieldindex(int ncid, nc_type xtype, const char *name, int *fieldidp);
int nc_inq_compound_fieldoffset(int ncid, nc_type xtype, int fieldid, size_t *offsetp);
int nc_inq_compound_fieldtype(int ncid, nc_type xtype, int fieldid, nc_type *field_typeidp);
int nc_inq_compound_fieldndims(int ncid, nc_type xtype, int fieldid, int *ndimsp);
int nc_inq_compound_fielddim_sizes(int ncid, nc_type xtype, int fieldid, int *dim_sizes);

int nc_def_vlen(int ncid, const char *name, nc_type base_typeid, nc_type *xtypep);
int nc_inq_vlen(int ncid, nc_type xtype, char *name, size_t *datum_sizep, nc_type *base_nc_typep);
int nc_free_vlen(nc_vlen_t *vl);
int nc_free_vlens(size_t nelems, nc_vlen_t vlens[]);

int nc_def_opaque(int ncid, size_t size, const char *name, nc_type *xtypep);
int nc_inq_opaque(int ncid, nc_type xtype, char *name, size_t *sizep);

/* Generic untyped variable & attribute access (atomic and user-defined types) */
int nc_put_var(int ncid, int varid, const void *op);
int nc_get_var(int ncid, int varid, void *ip);
int nc_put_var1(int ncid, int varid, const size_t *indexp, const void *op);
int nc_get_var1(int ncid, int varid, const size_t *indexp, void *ip);
int nc_put_vara(int ncid, int varid, const size_t *startp, const size_t *countp, const void *op);
int nc_get_vara(int ncid, int varid, const size_t *startp, const size_t *countp, void *ip);
int nc_put_vars(int ncid, int varid, const size_t *startp, const size_t *countp,
                const ptrdiff_t *stridep, const void *op);
int nc_get_vars(int ncid, int varid, const size_t *startp, const size_t *countp,
                const ptrdiff_t *stridep, void *ip);
int nc_put_att(int ncid, int varid, const char *name, nc_type xtype, size_t len, const void *op);
int nc_get_att(int ncid, int varid, const char *name, void *ip);

/* Memory helper for NC_STRING results */
int nc_free_string(size_t size, char **data);

/* Variable & attribute readers */
#define NETCDF_RUST_DECL_TYPED_READERS(suffix, ctype) \
    int nc_get_var_##suffix(int ncid, int varid, ctype *ip); \
    int nc_get_vara_##suffix(int ncid, int varid, const size_t *startp, const size_t *countp, ctype *ip); \
    int nc_get_vars_##suffix(int ncid, int varid, const size_t *startp, const size_t *countp, const ptrdiff_t *stridep, ctype *ip); \
    int nc_get_var1_##suffix(int ncid, int varid, const size_t *indexp, ctype *ip); \
    int nc_get_att_##suffix(int ncid, int varid, const char *name, ctype *ip);

NETCDF_RUST_DECL_TYPED_READERS(schar, signed char)
NETCDF_RUST_DECL_TYPED_READERS(uchar, unsigned char)
NETCDF_RUST_DECL_TYPED_READERS(short, short)
NETCDF_RUST_DECL_TYPED_READERS(ushort, unsigned short)
NETCDF_RUST_DECL_TYPED_READERS(int, int)
NETCDF_RUST_DECL_TYPED_READERS(uint, unsigned int)
NETCDF_RUST_DECL_TYPED_READERS(longlong, long long)
NETCDF_RUST_DECL_TYPED_READERS(ulonglong, unsigned long long)
NETCDF_RUST_DECL_TYPED_READERS(float, float)
NETCDF_RUST_DECL_TYPED_READERS(double, double)
NETCDF_RUST_DECL_TYPED_READERS(text, char)
NETCDF_RUST_DECL_TYPED_READERS(string, char *)

#undef NETCDF_RUST_DECL_TYPED_READERS

/* Variable & attribute writers */
#define NETCDF_RUST_DECL_TYPED_WRITERS(suffix, ctype) \
    int nc_put_var_##suffix(int ncid, int varid, const ctype *op); \
    int nc_put_vara_##suffix(int ncid, int varid, const size_t *startp, const size_t *countp, const ctype *op); \
    int nc_put_vars_##suffix(int ncid, int varid, const size_t *startp, const size_t *countp, const ptrdiff_t *stridep, const ctype *op); \
    int nc_put_var1_##suffix(int ncid, int varid, const size_t *indexp, const ctype *op);

#define NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(suffix, ctype) \
    int nc_put_att_##suffix(int ncid, int varid, const char *name, nc_type xtype, size_t len, const ctype *op);

NETCDF_RUST_DECL_TYPED_WRITERS(schar, signed char)
NETCDF_RUST_DECL_TYPED_WRITERS(uchar, unsigned char)
NETCDF_RUST_DECL_TYPED_WRITERS(short, short)
NETCDF_RUST_DECL_TYPED_WRITERS(ushort, unsigned short)
NETCDF_RUST_DECL_TYPED_WRITERS(int, int)
NETCDF_RUST_DECL_TYPED_WRITERS(uint, unsigned int)
NETCDF_RUST_DECL_TYPED_WRITERS(longlong, long long)
NETCDF_RUST_DECL_TYPED_WRITERS(ulonglong, unsigned long long)
NETCDF_RUST_DECL_TYPED_WRITERS(float, float)
NETCDF_RUST_DECL_TYPED_WRITERS(double, double)
NETCDF_RUST_DECL_TYPED_WRITERS(text, char)
NETCDF_RUST_DECL_TYPED_WRITERS(string, char *)

NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(schar, signed char)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(uchar, unsigned char)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(short, short)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(ushort, unsigned short)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(int, int)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(uint, unsigned int)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(longlong, long long)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(ulonglong, unsigned long long)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(float, float)
NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS(double, double)

int nc_put_att_text(int ncid, int varid, const char *name, size_t len, const char *op);
int nc_put_att_string(int ncid, int varid, const char *name, size_t len, const char **op);

#undef NETCDF_RUST_DECL_TYPED_WRITERS
#undef NETCDF_RUST_DECL_TYPED_NUM_ATTR_WRITERS

#ifdef __cplusplus
}
#endif

#endif /* NETCDF_RUST_C_ABI_H */
