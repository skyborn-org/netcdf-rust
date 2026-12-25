program f90_harness
    use, intrinsic :: iso_c_binding
    use netcdf_rust_nf90
    implicit none

    character(len=512) :: out_path
    character(len=256) :: vers, msg, dname, vname
    integer(c_int) :: ncid, status, fmt, ndims, nvars, ngatts, unlim
    integer(c_int) :: dim_x, dim_y, var_f, var_d, var_i, var_s
    integer(c_int) :: xtype, vndims, vnatts, dlen
    integer(c_int) :: vdimids(2), chunks(2)
    integer(c_int) :: storage, shuffle, deflate, dlevel
    integer(c_int) :: has_zstd, zlevel, qmode, qnsd, fletch
    real(c_float) :: data_f(3, 2), got_f(3, 2)
    real(c_double) :: data_d(3), got_d(3), scalar_d, got_scalar_d
    integer(c_int) :: data_i(3, 2), got_i(3, 2), sub_i(2, 2), big_i(5, 4)
    integer(c_int) :: empty_i(0, 2)
    integer :: i, j

    if (command_argument_count() /= 1) then
        write(*, '(a)') "usage: f90_harness <out.nc>"
        stop 2
    end if
    call get_command_argument(1, out_path)

    vers = nf90_inq_libvers()
    if (len_trim(vers) == 0) stop 1
    msg = nf90_strerror(nf90_noerr)
    if (len_trim(msg) == 0) stop 1

    ! Create NetCDF-4 file
    status = nf90_create(trim(out_path), ior(nf90_clobber, nf90_netcdf4), ncid)
    call check(status, "nf90_create")

    status = nf90_def_dim(ncid, "x", 3, dim_x)
    call check(status, "nf90_def_dim x")
    status = nf90_def_dim(ncid, "y", 2, dim_y)
    call check(status, "nf90_def_dim y")

    status = nf90_def_var(ncid, "temp_f", nf90_float, [dim_x, dim_y], var_f)
    call check(status, "nf90_def_var temp_f")
    status = nf90_def_var_chunking(ncid, var_f, nf90_chunked, [3, 2])
    call check(status, "nf90_def_var_chunking temp_f")
    status = nf90_def_var_quantize(ncid, var_f, nf90_quantize_bitgroom, 3)
    call check(status, "nf90_def_var_quantize temp_f")
    status = nf90_def_var_zstd(ncid, var_f, 3)
    call check(status, "nf90_def_var_zstd temp_f")
    status = nf90_def_var_fletcher32(ncid, var_f, nf90_fletcher32)
    call check(status, "nf90_def_var_fletcher32 temp_f")

    status = nf90_def_var(ncid, "vec_d", nf90_double, dim_x, var_d)
    call check(status, "nf90_def_var vec_d")
    status = nf90_def_var_deflate(ncid, var_d, 1, 1, 4)
    call check(status, "nf90_def_var_deflate vec_d")

    status = nf90_def_var(ncid, "grid_i", nf90_int, [dim_x, dim_y], var_i)
    call check(status, "nf90_def_var grid_i")

    status = nf90_def_var(ncid, "scalar_d", nf90_double, var_s)
    call check(status, "nf90_def_var scalar_d")

    status = nf90_enddef(ncid)
    call check(status, "nf90_enddef")
    status = nf90_redef(ncid)
    call check(status, "nf90_redef")
    status = nf90_enddef(ncid)
    call check(status, "nf90_enddef 2")

    do j = 1, 2
        do i = 1, 3
            data_f(i, j) = real(i * 10 + j, c_float) + 0.12345_c_float
            data_i(i, j) = i * 100 + j
        end do
    end do
    data_d = [1.5_c_double, 2.5_c_double, 3.5_c_double]
    scalar_d = 42.25_c_double

    status = nf90_put_var(ncid, var_f, data_f)
    call check(status, "nf90_put_var temp_f")
    status = nf90_put_var(ncid, var_d, data_d)
    call check(status, "nf90_put_var vec_d")
    status = nf90_put_var(ncid, var_i, data_i)
    call check(status, "nf90_put_var grid_i")
    status = nf90_put_var(ncid, var_s, scalar_d)
    call check(status, "nf90_put_var scalar_d")

    status = nf90_close(ncid)
    call check(status, "nf90_close write")

    ! Re-open and verify schema, filters, quantize, and values
    status = nf90_open(trim(out_path), nf90_nowrite, ncid)
    call check(status, "nf90_open")
    status = nf90_inquire(ncid, ndims, nvars, ngatts, unlim, fmt)
    call check(status, "nf90_inquire")
    if (fmt /= nf90_format_netcdf4 .or. ndims /= 2 .or. nvars /= 4) stop 1

    status = nf90_inq_dimid(ncid, "x", dim_x)
    call check(status, "nf90_inq_dimid x")
    status = nf90_inq_dim(ncid, dim_x, dname, dlen)
    call check(status, "nf90_inq_dim x")
    if (trim(dname) /= "x" .or. dlen /= 3) stop 1

    status = nf90_inq_varid(ncid, "temp_f", var_f)
    call check(status, "nf90_inq_varid temp_f")
    status = nf90_inq_var(ncid, var_f, vname, xtype, vndims, vdimids, vnatts)
    call check(status, "nf90_inq_var temp_f")
    if (trim(vname) /= "temp_f" .or. xtype /= nf90_float .or. vndims /= 2) stop 1
    if (vdimids(1) /= dim_x) stop 1

    status = nf90_inq_var_chunking(ncid, var_f, storage, chunks)
    call check(status, "nf90_inq_var_chunking temp_f")
    if (storage /= nf90_chunked .or. chunks(1) /= 3 .or. chunks(2) /= 2) stop 1

    status = nf90_inq_var_zstd(ncid, var_f, has_zstd, zlevel)
    call check(status, "nf90_inq_var_zstd temp_f")
    if (has_zstd /= 1 .or. zlevel /= 3) stop 1

    status = nf90_inq_var_quantize(ncid, var_f, qmode, qnsd)
    call check(status, "nf90_inq_var_quantize temp_f")
    if (qmode /= nf90_quantize_bitgroom .or. qnsd /= 3) stop 1

    status = nf90_inq_var_fletcher32(ncid, var_f, fletch)
    call check(status, "nf90_inq_var_fletcher32 temp_f")
    if (fletch /= nf90_fletcher32) stop 1

    status = nf90_inq_varid(ncid, "vec_d", var_d)
    call check(status, "nf90_inq_varid vec_d")
    status = nf90_inq_var_deflate(ncid, var_d, shuffle, deflate, dlevel)
    call check(status, "nf90_inq_var_deflate vec_d")
    if (shuffle /= 1 .or. deflate /= 1 .or. dlevel /= 4) stop 1

    status = nf90_get_var(ncid, var_f, got_f)
    call check(status, "nf90_get_var temp_f")
    do j = 1, 2
        do i = 1, 3
            if (abs(got_f(i, j) - data_f(i, j)) > 0.2_c_float) stop 1
        end do
    end do

    status = nf90_get_var(ncid, var_d, got_d)
    call check(status, "nf90_get_var vec_d")
    if (any(abs(got_d - data_d) > 1.0e-12_c_double)) stop 1

    status = nf90_inq_varid(ncid, "grid_i", var_i)
    call check(status, "nf90_inq_varid grid_i")
    status = nf90_get_var(ncid, var_i, got_i)
    call check(status, "nf90_get_var grid_i")
    if (any(got_i /= data_i)) stop 1

    ! Partial slice read (start=[2,1], count=[2,2])
    status = nf90_get_var(ncid, var_i, sub_i, start=[2, 1], count=[2, 2])
    call check(status, "nf90_get_var slice grid_i")
    if (any(sub_i /= data_i(2:3, 1:2))) stop 1

    ! Oversized buffer read must populate only 1:2, 1:2 and preserve sentinels elsewhere
    big_i = -999
    status = nf90_get_var(ncid, var_i, big_i, start=[2, 1], count=[2, 2])
    call check(status, "nf90_get_var oversized grid_i")
    if (any(big_i(1:2, 1:2) /= data_i(2:3, 1:2))) stop 1
    if (any(big_i(3:5, :) /= -999) .or. any(big_i(:, 3:4) /= -999)) stop 1

    ! Undersized buffer must be rejected with nf90_einval instead of overflowing
    status = nf90_get_var(ncid, var_i, sub_i, start=[1, 1], count=[3, 2])
    if (status /= nf90_einval) stop 1

    ! Zero-length slice must succeed safely without OOB indexing
    status = nf90_get_var(ncid, var_i, empty_i, start=[1, 1], count=[0, 2])
    call check(status, "nf90_get_var empty slice")

    status = nf90_inq_varid(ncid, "scalar_d", var_s)
    call check(status, "nf90_inq_varid scalar_d")
    status = nf90_get_var(ncid, var_s, got_scalar_d)
    call check(status, "nf90_get_var scalar_d")
    if (abs(got_scalar_d - scalar_d) > 1.0e-12_c_double) stop 1

    status = nf90_close(ncid)
    call check(status, "nf90_close read")

    write(*, '(a,1x,a)') "FORTRAN_HARNESS_OK", trim(vers)

contains

    subroutine check(st, label)
        integer(c_int), intent(in) :: st
        character(len=*), intent(in) :: label
        if (st /= nf90_noerr) then
            write(*, '(a,a,i0,1x,a)') trim(label), " failed: ", st, trim(nf90_strerror(st))
            stop 1
        end if
    end subroutine check

end program f90_harness
