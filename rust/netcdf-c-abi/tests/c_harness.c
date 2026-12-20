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
    if (argc != 3) {
        fprintf(stderr, "usage: %s <classic.nc> <nc4.nc>\n", argv[0]);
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

    printf("C_HARNESS_OK %s\n", vers);
    return 0;
}
