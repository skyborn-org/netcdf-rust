#include "netcdf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                 \
    do {                                                                            \
        int status_ = (expr);                                                       \
        if (status_ != NC_NOERR) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n",                          \
                    __FILE__, __LINE__, #expr, status_, nc_strerror(status_));      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

int main(int argc, char **argv) {
    if (argc != 3 && argc != 5) {
        fprintf(stderr, "usage: %s <classic.nc> <nc4.nc> [<classic_out.nc> <nc4_out.nc>]\n", argv[0]);
        return 2;
    }

    const char *vers = nc_inq_libvers();
    if (vers == NULL || vers[0] == '\0') {
        fprintf(stderr, "FAIL: empty nc_inq_libvers()\n");
        return 1;
    }

    /* Classic file smoke test */
    int ncid = -1;
    int fmt = -1;
    int fx = -1;
    int mode = -1;
    int ndims = -1, nvars = -1, natts = -1, unlim = -2;
    CHECK(nc_open(argv[1], NC_NOWRITE, &ncid));
    CHECK(nc_inq_format(ncid, &fmt));
    CHECK(nc_inq_format_extended(ncid, &fx, &mode));
    if (fmt != NC_FORMAT_CLASSIC || fx != NC_FORMATX_NC3 || mode != NC_NOWRITE) {
        fprintf(stderr, "FAIL: unexpected classic format %d/%d/%d\n", fmt, fx, mode);
        return 1;
    }
    CHECK(nc_inq(ncid, &ndims, &nvars, &natts, &unlim));
    if (ndims < 1 || nvars < 1) {
        fprintf(stderr, "FAIL: empty classic schema\n");
        return 1;
    }
    int varid = -1;
    CHECK(nc_inq_varid(ncid, "temp", &varid));
    size_t start[2] = {0, 1};
    size_t count[2] = {2, 2};
    ptrdiff_t stride[2] = {2, 2};
    double slice[4] = {0};
    CHECK(nc_get_vars_double(ncid, varid, start, count, stride, slice));
    if (fabs(slice[0] - 20.5) > 0.0 || fabs(slice[3] - 120.75) > 0.0) {
        fprintf(stderr, "FAIL: unexpected classic slice values %.2f %.2f\n", slice[0], slice[3]);
        return 1;
    }
    CHECK(nc_close(ncid));

    /* NetCDF-4 file smoke test (groups, chunking, deflate, strings) */
    CHECK(nc_open(argv[2], NC_NOWRITE, &ncid));
    CHECK(nc_inq_format(ncid, &fmt));
    if (fmt != NC_FORMAT_NETCDF4) {
        fprintf(stderr, "FAIL: expected NC_FORMAT_NETCDF4, got %d\n", fmt);
        return 1;
    }
    int field_id = -1;
    int storage = -1;
    size_t chunks[2] = {0, 0};
    int shuffle = -1, deflate = -1, level = -1;
    CHECK(nc_inq_varid(ncid, "field", &field_id));
    CHECK(nc_inq_var_chunking(ncid, field_id, &storage, chunks));
    CHECK(nc_inq_var_deflate(ncid, field_id, &shuffle, &deflate, &level));
    if (storage != NC_CHUNKED || chunks[0] != 2 || chunks[1] != 3 || shuffle != 1 || deflate != 1 || level != 4) {
        fprintf(stderr, "FAIL: unexpected NC4 storage metadata\n");
        return 1;
    }
    int names_id = -1;
    char *strs[3] = {NULL, NULL, NULL};
    CHECK(nc_inq_varid(ncid, "names", &names_id));
    CHECK(nc_get_var_string(ncid, names_id, strs));
    if (strcmp(strs[0], "one") != 0 || strcmp(strs[2], "three") != 0) {
        fprintf(stderr, "FAIL: unexpected NC4 string payload\n");
        nc_free_string(3, strs);
        return 1;
    }
    CHECK(nc_free_string(3, strs));

    int sub_ncid = -1;
    int vals_id = -1;
    int vals[6] = {0};
    CHECK(nc_inq_grp_ncid(ncid, "sub", &sub_ncid));
    CHECK(nc_inq_varid(sub_ncid, "vals", &vals_id));
    CHECK(nc_get_var_int(sub_ncid, vals_id, vals));
    if (vals[0] != 10 || vals[5] != 60) {
        fprintf(stderr, "FAIL: unexpected subgroup values %d %d\n", vals[0], vals[5]);
        return 1;
    }
    CHECK(nc_close(ncid));

    if (argc == 5) {
        /* Classic create -> define -> write -> sync -> redef -> close -> re-read */
        int c_ncid = -1, c_tdim = -1, c_xdim = -1, c_tvar = -1, c_cvar = -1, c_svar = -1;
        int c_dims[2] = {0, 0};
        double c_fill = -999.0;
        CHECK(nc_create(argv[3], NC_CLOBBER, &c_ncid));
        if (nc_redef(c_ncid) != NC_EINDEFINE) {
            fprintf(stderr, "FAIL: expected NC_EINDEFINE on duplicate nc_redef\n");
            return 1;
        }
        CHECK(nc_def_dim(c_ncid, "time", NC_UNLIMITED, &c_tdim));
        CHECK(nc_def_dim(c_ncid, "x", 4, &c_xdim));
        c_dims[0] = c_tdim;
        c_dims[1] = c_xdim;
        CHECK(nc_def_var(c_ncid, "temp", NC_DOUBLE, 2, c_dims, &c_tvar));
        CHECK(nc_def_var(c_ncid, "label", NC_CHAR, 1, &c_xdim, &c_cvar));
        CHECK(nc_def_var(c_ncid, "scalar_v", NC_FLOAT, 0, NULL, &c_svar));
        CHECK(nc_def_var_fill(c_ncid, c_tvar, NC_FILL, &c_fill));
        CHECK(nc_put_att_text(c_ncid, c_tvar, "units", 1, "K"));
        double c_scale[2] = {1.5, -2.5};
        CHECK(nc_put_att_double(c_ncid, NC_GLOBAL, "scale", NC_DOUBLE, 2, c_scale));
        double c_in_def[1] = {0.0};
        if (nc_put_var_double(c_ncid, c_svar, c_in_def) != NC_EINDEFINE) {
            fprintf(stderr, "FAIL: expected NC_EINDEFINE on put_var in define mode\n");
            return 1;
        }
        CHECK(nc_enddef(c_ncid));
        if (nc_def_dim(c_ncid, "late", 2, &c_tdim) != NC_ENOTINDEFINE) {
            fprintf(stderr, "FAIL: expected NC_ENOTINDEFINE on def_dim in data mode\n");
            return 1;
        }
        size_t w_start[2] = {0, 0};
        size_t w_count[2] = {2, 4};
        double w_vals[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        CHECK(nc_put_vara_double(c_ncid, c_tvar, w_start, w_count, w_vals));
        size_t w_idx[2] = {2, 1};
        double w_one = 99.5;
        CHECK(nc_put_var1_double(c_ncid, c_tvar, w_idx, &w_one));
        size_t ws_start[2] = {2, 0};
        size_t ws_count[2] = {1, 2};
        ptrdiff_t ws_stride[2] = {1, 2};
        double ws_vals[2] = {10.0, 12.0};
        CHECK(nc_put_vars_double(c_ncid, c_tvar, ws_start, ws_count, ws_stride, ws_vals));
        CHECK(nc_put_var_text(c_ncid, c_cvar, "WXYZ"));
        float c_scalar = 4.25f;
        CHECK(nc_put_var_float(c_ncid, c_svar, &c_scalar));
        CHECK(nc_sync(c_ncid));
        CHECK(nc_redef(c_ncid));
        CHECK(nc_put_att_text(c_ncid, NC_GLOBAL, "note", 4, "sync"));
        CHECK(nc_enddef(c_ncid));
        CHECK(nc_close(c_ncid));

        /* NC_NOCLOBBER must reject overwriting an existing file */
        int dup_ncid = -1;
        if (nc_create(argv[3], NC_NOCLOBBER, &dup_ncid) != NC_EEXIST) {
            fprintf(stderr, "FAIL: expected NC_EEXIST for NC_NOCLOBBER\n");
            return 1;
        }

        /* Re-open classic output and verify */
        CHECK(nc_open(argv[3], NC_NOWRITE, &c_ncid));
        CHECK(nc_inq_varid(c_ncid, "temp", &c_tvar));
        double r_vals[12] = {0};
        CHECK(nc_get_var_double(c_ncid, c_tvar, r_vals));
        if (fabs(r_vals[0] - 1.0) > 0.0 || fabs(r_vals[8] - 10.0) > 0.0 ||
            fabs(r_vals[9] - 99.5) > 0.0 || fabs(r_vals[10] - 12.0) > 0.0 ||
            fabs(r_vals[11] - (-999.0)) > 0.0) {
            fprintf(stderr, "FAIL: unexpected classic round-trip values\n");
            return 1;
        }
        CHECK(nc_close(c_ncid));

        /* NetCDF-4 create -> group -> chunking/deflate/fill/strings -> close -> re-read */
        int n_ncid = -1, n_grp = -1, n_x = -1, n_s = -1, n_fvar = -1, n_svar = -1, n_gvar = -1;
        size_t n_chunks[1] = {3};
        const char *n_tags[2] = {"east", "west"};
        const char *n_strs[2] = {"hello", "world"};
        const char *n_fill_s = "MISSING";
        CHECK(nc_create(argv[4], NC_CLOBBER | NC_NETCDF4, &n_ncid));
        CHECK(nc_def_dim(n_ncid, "x", 6, &n_x));
        CHECK(nc_def_dim(n_ncid, "s", 2, &n_s));
        CHECK(nc_def_grp(n_ncid, "sub", &n_grp));
        CHECK(nc_def_var(n_ncid, "field", NC_FLOAT, 1, &n_x, &n_fvar));
        CHECK(nc_def_var_chunking(n_ncid, n_fvar, NC_CHUNKED, n_chunks));
        CHECK(nc_def_var_deflate(n_ncid, n_fvar, 1, 1, 4));
        CHECK(nc_def_var(n_ncid, "names", NC_STRING, 1, &n_s, &n_svar));
        CHECK(nc_def_var_fill(n_ncid, n_svar, NC_FILL, &n_fill_s));
        CHECK(nc_put_att_string(n_ncid, NC_GLOBAL, "tags", 2, n_tags));
        CHECK(nc_def_var(n_grp, "vals", NC_INT, 1, &n_x, &n_gvar));
        CHECK(nc_enddef(n_ncid));
        float n_fdata[6] = {0.0f, 1.5f, 3.0f, 4.5f, 6.0f, 7.5f};
        CHECK(nc_put_var_float(n_ncid, n_fvar, n_fdata));
        CHECK(nc_put_var_string(n_ncid, n_svar, n_strs));
        int n_gdata[6] = {10, 20, 30, 40, 50, 60};
        CHECK(nc_put_var_int(n_grp, n_gvar, n_gdata));
        CHECK(nc_close(n_ncid));

        CHECK(nc_open(argv[4], NC_NOWRITE, &n_ncid));
        CHECK(nc_inq_varid(n_ncid, "field", &n_fvar));
        float n_rfdata[6] = {0};
        CHECK(nc_get_var_float(n_ncid, n_fvar, n_rfdata));
        if (fabsf(n_rfdata[5] - 7.5f) > 0.0f) {
            fprintf(stderr, "FAIL: unexpected NC4 round-trip float %f\n", n_rfdata[5]);
            return 1;
        }
        CHECK(nc_inq_varid(n_ncid, "names", &n_svar));
        char *n_rstrs[2] = {NULL, NULL};
        CHECK(nc_get_var_string(n_ncid, n_svar, n_rstrs));
        if (strcmp(n_rstrs[0], "hello") != 0 || strcmp(n_rstrs[1], "world") != 0) {
            fprintf(stderr, "FAIL: unexpected NC4 round-trip strings\n");
            nc_free_string(2, n_rstrs);
            return 1;
        }
        CHECK(nc_free_string(2, n_rstrs));
        CHECK(nc_inq_grp_ncid(n_ncid, "sub", &n_grp));
        CHECK(nc_inq_varid(n_grp, "vals", &n_gvar));
        int n_rgdata[6] = {0};
        CHECK(nc_get_var_int(n_grp, n_gvar, n_rgdata));
        if (n_rgdata[0] != 10 || n_rgdata[5] != 60) {
            fprintf(stderr, "FAIL: unexpected NC4 round-trip subgroup ints\n");
            return 1;
        }
        CHECK(nc_close(n_ncid));
    }

    printf("C_HARNESS_OK %s\n", vers);
    return 0;
}
