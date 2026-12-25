! Minimal Fortran 90/2003 (iso_c_binding) module wrapping `libnetcdf_c_abi`
! for Classic (CDF-1/2/5) and NetCDF-4 (deflate, Zstd, quantize, Fletcher-32).
! Compatible with gfortran 4.8.5+ without Fortran 2018 assumed-rank features.

module netcdf_rust_nf90
    use, intrinsic :: iso_c_binding
    implicit none
    private

    ! NetCDF type codes
    integer(c_int), parameter, public :: nf90_nat    = 0
    integer(c_int), parameter, public :: nf90_byte   = 1
    integer(c_int), parameter, public :: nf90_int1   = 1
    integer(c_int), parameter, public :: nf90_char   = 2
    integer(c_int), parameter, public :: nf90_short  = 3
    integer(c_int), parameter, public :: nf90_int2   = 3
    integer(c_int), parameter, public :: nf90_int    = 4
    integer(c_int), parameter, public :: nf90_int4   = 4
    integer(c_int), parameter, public :: nf90_float  = 5
    integer(c_int), parameter, public :: nf90_real   = 5
    integer(c_int), parameter, public :: nf90_real4  = 5
    integer(c_int), parameter, public :: nf90_double = 6
    integer(c_int), parameter, public :: nf90_real8  = 6
    integer(c_int), parameter, public :: nf90_ubyte  = 7
    integer(c_int), parameter, public :: nf90_ushort = 8
    integer(c_int), parameter, public :: nf90_uint   = 9
    integer(c_int), parameter, public :: nf90_int64  = 10
    integer(c_int), parameter, public :: nf90_uint64 = 11
    integer(c_int), parameter, public :: nf90_string = 12

    ! Special selectors and limits
    integer(c_int), parameter, public :: nf90_global    = -1
    integer(c_int), parameter, public :: nf90_unlimited = 0
    integer(c_int), parameter, public :: nf90_max_name  = 256

    ! Open and creation mode flags
    integer(c_int), parameter, public :: nf90_nowrite       = 0
    integer(c_int), parameter, public :: nf90_write         = 1
    integer(c_int), parameter, public :: nf90_clobber       = 0
    integer(c_int), parameter, public :: nf90_noclobber     = 4
    integer(c_int), parameter, public :: nf90_64bit_data    = 32
    integer(c_int), parameter, public :: nf90_classic_model = 256
    integer(c_int), parameter, public :: nf90_64bit_offset  = 512
    integer(c_int), parameter, public :: nf90_netcdf4       = 4096

    ! Format constants
    integer(c_int), parameter, public :: nf90_format_classic         = 1
    integer(c_int), parameter, public :: nf90_format_64bit_offset    = 2
    integer(c_int), parameter, public :: nf90_format_netcdf4         = 3
    integer(c_int), parameter, public :: nf90_format_netcdf4_classic = 4
    integer(c_int), parameter, public :: nf90_format_64bit_data      = 5

    ! Storage layout constants
    integer(c_int), parameter, public :: nf90_chunked    = 0
    integer(c_int), parameter, public :: nf90_contiguous = 1
    integer(c_int), parameter, public :: nf90_compact    = 2

    ! Fill, checksum, and quantize constants
    integer(c_int), parameter, public :: nf90_fill                = 0
    integer(c_int), parameter, public :: nf90_nofill              = 256
    integer(c_int), parameter, public :: nf90_nochecksum          = 0
    integer(c_int), parameter, public :: nf90_fletcher32          = 1
    integer(c_int), parameter, public :: nf90_noquantize          = 0
    integer(c_int), parameter, public :: nf90_quantize_bitgroom   = 1
    integer(c_int), parameter, public :: nf90_quantize_granularbr = 2
    integer(c_int), parameter, public :: nf90_quantize_bitround   = 3

    ! Standard status codes
    integer(c_int), parameter, public :: nf90_noerr        = 0
    integer(c_int), parameter, public :: nf90_ebadid       = -33
    integer(c_int), parameter, public :: nf90_eexist       = -35
    integer(c_int), parameter, public :: nf90_einval       = -36
    integer(c_int), parameter, public :: nf90_eperm        = -37
    integer(c_int), parameter, public :: nf90_enotindefine = -38
    integer(c_int), parameter, public :: nf90_eindefine    = -39
    integer(c_int), parameter, public :: nf90_einvalcoords = -40
    integer(c_int), parameter, public :: nf90_enameinuse   = -42
    integer(c_int), parameter, public :: nf90_enotatt      = -43
    integer(c_int), parameter, public :: nf90_ebadtype     = -45
    integer(c_int), parameter, public :: nf90_ebaddim      = -46
    integer(c_int), parameter, public :: nf90_enotvar      = -49
    integer(c_int), parameter, public :: nf90_eglobal      = -50
    integer(c_int), parameter, public :: nf90_enotnc       = -51
    integer(c_int), parameter, public :: nf90_ests         = -52
    integer(c_int), parameter, public :: nf90_emaxname     = -53
    integer(c_int), parameter, public :: nf90_eunlimit     = -54
    integer(c_int), parameter, public :: nf90_echar        = -56
    integer(c_int), parameter, public :: nf90_eedge        = -57
    integer(c_int), parameter, public :: nf90_estride      = -58
    integer(c_int), parameter, public :: nf90_erange       = -60
    integer(c_int), parameter, public :: nf90_enomem       = -61
    integer(c_int), parameter, public :: nf90_edimsize     = -63
    integer(c_int), parameter, public :: nf90_eio          = -68
    integer(c_int), parameter, public :: nf90_ehdferr      = -101
    integer(c_int), parameter, public :: nf90_ecantread    = -102
    integer(c_int), parameter, public :: nf90_ecantwrite   = -103
    integer(c_int), parameter, public :: nf90_ecantcreate  = -104
    integer(c_int), parameter, public :: nf90_enotnc4      = -111
    integer(c_int), parameter, public :: nf90_ebadgrpid    = -116
    integer(c_int), parameter, public :: nf90_enogrp       = -125

    ! Public procedures & generic interfaces
    public :: nf90_open, nf90_create, nf90_close, nf90_enddef, nf90_redef, nf90_sync
    public :: nf90_strerror, nf90_inq_libvers
    public :: nf90_def_dim, nf90_def_var
    public :: nf90_def_var_chunking, nf90_def_var_deflate, nf90_def_var_zstd
    public :: nf90_def_var_quantize, nf90_def_var_fletcher32
    public :: nf90_put_var, nf90_get_var
    public :: nf90_inq, nf90_inquire, nf90_inq_format, nf90_inq_ndims, nf90_inq_nvars
    public :: nf90_inq_natts, nf90_inq_unlimdim
    public :: nf90_inq_dim, nf90_inquire_dimension, nf90_inq_dimid, nf90_inq_dimname, nf90_inq_dimlen
    public :: nf90_inq_var, nf90_inquire_variable, nf90_inq_varid, nf90_inq_varname
    public :: nf90_inq_vartype, nf90_inq_varndims, nf90_inq_vardimid, nf90_inq_varnatts
    public :: nf90_inq_var_chunking, nf90_inq_var_deflate, nf90_inq_var_zstd
    public :: nf90_inq_var_quantize, nf90_inq_var_fletcher32

    interface nf90_def_var
        module procedure nf90_def_var_scalar
        module procedure nf90_def_var_onedim
        module procedure nf90_def_var_manydims
    end interface nf90_def_var

    interface nf90_put_var
        module procedure nf90_put_var_0d_real
        module procedure nf90_put_var_1d_real
        module procedure nf90_put_var_2d_real
        module procedure nf90_put_var_3d_real
        module procedure nf90_put_var_4d_real
        module procedure nf90_put_var_0d_double
        module procedure nf90_put_var_1d_double
        module procedure nf90_put_var_2d_double
        module procedure nf90_put_var_3d_double
        module procedure nf90_put_var_4d_double
        module procedure nf90_put_var_0d_int
        module procedure nf90_put_var_1d_int
        module procedure nf90_put_var_2d_int
        module procedure nf90_put_var_3d_int
        module procedure nf90_put_var_4d_int
    end interface nf90_put_var

    interface nf90_get_var
        module procedure nf90_get_var_0d_real
        module procedure nf90_get_var_1d_real
        module procedure nf90_get_var_2d_real
        module procedure nf90_get_var_3d_real
        module procedure nf90_get_var_4d_real
        module procedure nf90_get_var_0d_double
        module procedure nf90_get_var_1d_double
        module procedure nf90_get_var_2d_double
        module procedure nf90_get_var_3d_double
        module procedure nf90_get_var_4d_double
        module procedure nf90_get_var_0d_int
        module procedure nf90_get_var_1d_int
        module procedure nf90_get_var_2d_int
        module procedure nf90_get_var_3d_int
        module procedure nf90_get_var_4d_int
    end interface nf90_get_var

    interface
        function c_nc_open(path, mode, ncidp) bind(C, name="nc_open") result(status)
            import :: c_char, c_int
            character(kind=c_char), dimension(*), intent(in) :: path
            integer(c_int), value :: mode
            integer(c_int), intent(out) :: ncidp
            integer(c_int) :: status
        end function c_nc_open

        function c_nc_create(path, cmode, ncidp) bind(C, name="nc_create") result(status)
            import :: c_char, c_int
            character(kind=c_char), dimension(*), intent(in) :: path
            integer(c_int), value :: cmode
            integer(c_int), intent(out) :: ncidp
            integer(c_int) :: status
        end function c_nc_create

        function c_nc_close(ncid) bind(C, name="nc_close") result(status)
            import :: c_int
            integer(c_int), value :: ncid
            integer(c_int) :: status
        end function c_nc_close

        function c_nc_redef(ncid) bind(C, name="nc_redef") result(status)
            import :: c_int
            integer(c_int), value :: ncid
            integer(c_int) :: status
        end function c_nc_redef

        function c_nc_enddef(ncid) bind(C, name="nc_enddef") result(status)
            import :: c_int
            integer(c_int), value :: ncid
            integer(c_int) :: status
        end function c_nc_enddef

        function c_nc_sync(ncid) bind(C, name="nc_sync") result(status)
            import :: c_int
            integer(c_int), value :: ncid
            integer(c_int) :: status
        end function c_nc_sync

        function c_nc_strerror(ncerr) bind(C, name="nc_strerror") result(msg)
            import :: c_int, c_ptr
            integer(c_int), value :: ncerr
            type(c_ptr) :: msg
        end function c_nc_strerror

        function c_nc_inq_libvers() bind(C, name="nc_inq_libvers") result(msg)
            import :: c_ptr
            type(c_ptr) :: msg
        end function c_nc_inq_libvers

        function c_nc_inq_format(ncid, formatp) bind(C, name="nc_inq_format") result(status)
            import :: c_int
            integer(c_int), value :: ncid
            integer(c_int), intent(out) :: formatp
            integer(c_int) :: status
        end function c_nc_inq_format

        function c_nc_inq(ncid, ndimsp, nvarsp, ngattsp, unlimdimidp) bind(C, name="nc_inq") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid
            type(c_ptr), value :: ndimsp, nvarsp, ngattsp, unlimdimidp
            integer(c_int) :: status
        end function c_nc_inq

        function c_nc_def_dim(ncid, name, len, idp) bind(C, name="nc_def_dim") result(status)
            import :: c_char, c_int, c_size_t
            integer(c_int), value :: ncid
            character(kind=c_char), dimension(*), intent(in) :: name
            integer(c_size_t), value :: len
            integer(c_int), intent(out) :: idp
            integer(c_int) :: status
        end function c_nc_def_dim

        function c_nc_inq_dimid(ncid, name, idp) bind(C, name="nc_inq_dimid") result(status)
            import :: c_char, c_int
            integer(c_int), value :: ncid
            character(kind=c_char), dimension(*), intent(in) :: name
            integer(c_int), intent(out) :: idp
            integer(c_int) :: status
        end function c_nc_inq_dimid

        function c_nc_inq_dim(ncid, dimid, name, lenp) bind(C, name="nc_inq_dim") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, dimid
            type(c_ptr), value :: name, lenp
            integer(c_int) :: status
        end function c_nc_inq_dim

        function c_nc_def_var(ncid, name, xtype, ndims, dimidsp, varidp) bind(C, name="nc_def_var") result(status)
            import :: c_char, c_int, c_ptr
            integer(c_int), value :: ncid, xtype, ndims
            character(kind=c_char), dimension(*), intent(in) :: name
            type(c_ptr), value :: dimidsp
            integer(c_int), intent(out) :: varidp
            integer(c_int) :: status
        end function c_nc_def_var

        function c_nc_inq_varid(ncid, name, varidp) bind(C, name="nc_inq_varid") result(status)
            import :: c_char, c_int
            integer(c_int), value :: ncid
            character(kind=c_char), dimension(*), intent(in) :: name
            integer(c_int), intent(out) :: varidp
            integer(c_int) :: status
        end function c_nc_inq_varid

        function c_nc_inq_var(ncid, varid, name, xtypep, ndimsp, dimidsp, nattsp) bind(C, name="nc_inq_var") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: name, xtypep, ndimsp, dimidsp, nattsp
            integer(c_int) :: status
        end function c_nc_inq_var

        function c_nc_def_var_chunking(ncid, varid, storage, chunksizesp) bind(C, name="nc_def_var_chunking") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid, storage
            type(c_ptr), value :: chunksizesp
            integer(c_int) :: status
        end function c_nc_def_var_chunking

        function c_nc_inq_var_chunking(ncid, varid, storagep, chunksizesp) bind(C, name="nc_inq_var_chunking") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: storagep, chunksizesp
            integer(c_int) :: status
        end function c_nc_inq_var_chunking

        function c_nc_def_var_deflate(ncid, varid, shuffle, deflate, level) bind(C, name="nc_def_var_deflate") result(status)
            import :: c_int
            integer(c_int), value :: ncid, varid, shuffle, deflate, level
            integer(c_int) :: status
        end function c_nc_def_var_deflate

        function c_nc_inq_var_deflate(ncid, varid, shufflep, deflatep, levelp) bind(C, name="nc_inq_var_deflate") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: shufflep, deflatep, levelp
            integer(c_int) :: status
        end function c_nc_inq_var_deflate

        function c_nc_def_var_zstd(ncid, varid, level) bind(C, name="nc_def_var_zstd") result(status)
            import :: c_int
            integer(c_int), value :: ncid, varid, level
            integer(c_int) :: status
        end function c_nc_def_var_zstd

        function c_nc_inq_var_zstd(ncid, varid, hasfilterp, levelp) bind(C, name="nc_inq_var_zstd") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: hasfilterp, levelp
            integer(c_int) :: status
        end function c_nc_inq_var_zstd

        function c_nc_def_var_quantize(ncid, varid, quantize_mode, nsd) bind(C, name="nc_def_var_quantize") result(status)
            import :: c_int
            integer(c_int), value :: ncid, varid, quantize_mode, nsd
            integer(c_int) :: status
        end function c_nc_def_var_quantize

        function c_nc_inq_var_quantize(ncid, varid, quantize_modep, nsdp) bind(C, name="nc_inq_var_quantize") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: quantize_modep, nsdp
            integer(c_int) :: status
        end function c_nc_inq_var_quantize

        function c_nc_def_var_fletcher32(ncid, varid, fletcher32) bind(C, name="nc_def_var_fletcher32") result(status)
            import :: c_int
            integer(c_int), value :: ncid, varid, fletcher32
            integer(c_int) :: status
        end function c_nc_def_var_fletcher32

        function c_nc_inq_var_fletcher32(ncid, varid, fletcher32p) bind(C, name="nc_inq_var_fletcher32") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: fletcher32p
            integer(c_int) :: status
        end function c_nc_inq_var_fletcher32

        function c_nc_put_var_float(ncid, varid, op) bind(C, name="nc_put_var_float") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: op
            integer(c_int) :: status
        end function c_nc_put_var_float

        function c_nc_put_vars_float(ncid, varid, startp, countp, stridep, op) bind(C, name="nc_put_vars_float") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, op
            integer(c_int) :: status
        end function c_nc_put_vars_float

        function c_nc_get_var_float(ncid, varid, ip) bind(C, name="nc_get_var_float") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: ip
            integer(c_int) :: status
        end function c_nc_get_var_float

        function c_nc_get_vars_float(ncid, varid, startp, countp, stridep, ip) bind(C, name="nc_get_vars_float") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, ip
            integer(c_int) :: status
        end function c_nc_get_vars_float

        function c_nc_put_var_double(ncid, varid, op) bind(C, name="nc_put_var_double") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: op
            integer(c_int) :: status
        end function c_nc_put_var_double

        function c_nc_put_vars_double(ncid, varid, startp, countp, stridep, op) bind(C, name="nc_put_vars_double") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, op
            integer(c_int) :: status
        end function c_nc_put_vars_double

        function c_nc_get_var_double(ncid, varid, ip) bind(C, name="nc_get_var_double") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: ip
            integer(c_int) :: status
        end function c_nc_get_var_double

        function c_nc_get_vars_double(ncid, varid, startp, countp, stridep, ip) bind(C, name="nc_get_vars_double") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, ip
            integer(c_int) :: status
        end function c_nc_get_vars_double

        function c_nc_put_var_int(ncid, varid, op) bind(C, name="nc_put_var_int") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: op
            integer(c_int) :: status
        end function c_nc_put_var_int

        function c_nc_put_vars_int(ncid, varid, startp, countp, stridep, op) bind(C, name="nc_put_vars_int") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, op
            integer(c_int) :: status
        end function c_nc_put_vars_int

        function c_nc_get_var_int(ncid, varid, ip) bind(C, name="nc_get_var_int") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: ip
            integer(c_int) :: status
        end function c_nc_get_var_int

        function c_nc_get_vars_int(ncid, varid, startp, countp, stridep, ip) bind(C, name="nc_get_vars_int") result(status)
            import :: c_int, c_ptr
            integer(c_int), value :: ncid, varid
            type(c_ptr), value :: startp, countp, stridep, ip
            integer(c_int) :: status
        end function c_nc_get_vars_int
    end interface

contains

    subroutine c_buf_to_f_str(cbuf, fstr)
        character(kind=c_char), dimension(*), intent(in) :: cbuf
        character(len=*), intent(out) :: fstr
        integer :: i, n
        fstr = ""
        n = len(fstr)
        do i = 1, n
            if (cbuf(i) == c_null_char) exit
            fstr(i:i) = cbuf(i)
        end do
    end subroutine c_buf_to_f_str

    function c_ptr_to_f_str(ptr) result(res)
        type(c_ptr), intent(in) :: ptr
        character(len=256) :: res
        character(kind=c_char), pointer :: chars(:)
        integer :: i
        res = ""
        if (.not. c_associated(ptr)) return
        call c_f_pointer(ptr, chars, [256])
        do i = 1, 256
            if (chars(i) == c_null_char) exit
            res(i:i) = chars(i)
        end do
    end function c_ptr_to_f_str

    function nf90_strerror(ncerr) result(msg)
        integer(c_int), intent(in) :: ncerr
        character(len=256) :: msg
        msg = c_ptr_to_f_str(c_nc_strerror(ncerr))
    end function nf90_strerror

    function nf90_inq_libvers() result(vers)
        character(len=256) :: vers
        vers = c_ptr_to_f_str(c_nc_inq_libvers())
    end function nf90_inq_libvers

    function nf90_open(path, mode, ncid) result(status)
        character(len=*), intent(in) :: path
        integer(c_int), intent(in) :: mode
        integer(c_int), intent(out) :: ncid
        integer(c_int) :: status
        status = c_nc_open(trim(path) // c_null_char, mode, ncid)
    end function nf90_open

    function nf90_create(path, cmode, ncid) result(status)
        character(len=*), intent(in) :: path
        integer(c_int), intent(in) :: cmode
        integer(c_int), intent(out) :: ncid
        integer(c_int) :: status
        status = c_nc_create(trim(path) // c_null_char, cmode, ncid)
    end function nf90_create

    function nf90_close(ncid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int) :: status
        status = c_nc_close(ncid)
    end function nf90_close

    function nf90_redef(ncid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int) :: status
        status = c_nc_redef(ncid)
    end function nf90_redef

    function nf90_enddef(ncid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int) :: status
        status = c_nc_enddef(ncid)
    end function nf90_enddef

    function nf90_sync(ncid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int) :: status
        status = c_nc_sync(ncid)
    end function nf90_sync

    function nf90_inq_format(ncid, formatNum) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out) :: formatNum
        integer(c_int) :: status
        status = c_nc_inq_format(ncid, formatNum)
    end function nf90_inq_format

    function nf90_inquire(ncid, nDimensions, nVariables, nAttributes, unlimitedDimId, formatNum) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out), optional, target :: nDimensions, nVariables, nAttributes, unlimitedDimId
        integer(c_int), intent(out), optional :: formatNum
        integer(c_int) :: status
        type(c_ptr) :: p_nd, p_nv, p_na, p_un

        p_nd = c_null_ptr
        p_nv = c_null_ptr
        p_na = c_null_ptr
        p_un = c_null_ptr
        if (present(nDimensions)) p_nd = c_loc(nDimensions)
        if (present(nVariables))  p_nv = c_loc(nVariables)
        if (present(nAttributes)) p_na = c_loc(nAttributes)
        if (present(unlimitedDimId)) p_un = c_loc(unlimitedDimId)

        status = c_nc_inq(ncid, p_nd, p_nv, p_na, p_un)
        if (status == nf90_noerr .and. present(formatNum)) then
            status = c_nc_inq_format(ncid, formatNum)
        end if
    end function nf90_inquire

    function nf90_inq(ncid, ndims, nvars, ngatts, unlimdimid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out), optional :: ndims, nvars, ngatts, unlimdimid
        integer(c_int) :: status
        status = nf90_inquire(ncid, nDimensions=ndims, nVariables=nvars, nAttributes=ngatts, unlimitedDimId=unlimdimid)
    end function nf90_inq

    function nf90_inq_ndims(ncid, ndims) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out) :: ndims
        integer(c_int) :: status
        status = nf90_inquire(ncid, nDimensions=ndims)
    end function nf90_inq_ndims

    function nf90_inq_nvars(ncid, nvars) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out) :: nvars
        integer(c_int) :: status
        status = nf90_inquire(ncid, nVariables=nvars)
    end function nf90_inq_nvars

    function nf90_inq_natts(ncid, ngatts) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out) :: ngatts
        integer(c_int) :: status
        status = nf90_inquire(ncid, nAttributes=ngatts)
    end function nf90_inq_natts

    function nf90_inq_unlimdim(ncid, unlimdimid) result(status)
        integer(c_int), intent(in) :: ncid
        integer(c_int), intent(out) :: unlimdimid
        integer(c_int) :: status
        status = nf90_inquire(ncid, unlimitedDimId=unlimdimid)
    end function nf90_inq_unlimdim

    function nf90_def_dim(ncid, name, len, dimid) result(status)
        integer(c_int), intent(in) :: ncid
        character(len=*), intent(in) :: name
        integer(c_int), intent(in) :: len
        integer(c_int), intent(out) :: dimid
        integer(c_int) :: status
        status = c_nc_def_dim(ncid, trim(name) // c_null_char, int(len, c_size_t), dimid)
    end function nf90_def_dim

    function nf90_inq_dimid(ncid, name, dimid) result(status)
        integer(c_int), intent(in) :: ncid
        character(len=*), intent(in) :: name
        integer(c_int), intent(out) :: dimid
        integer(c_int) :: status
        status = c_nc_inq_dimid(ncid, trim(name) // c_null_char, dimid)
    end function nf90_inq_dimid

    function nf90_inquire_dimension(ncid, dimid, name, len) result(status)
        integer(c_int), intent(in) :: ncid, dimid
        character(len=*), intent(out), optional :: name
        integer(c_int), intent(out), optional :: len
        integer(c_int) :: status
        character(kind=c_char), dimension(nf90_max_name + 1), target :: c_name
        integer(c_size_t), target :: c_len
        type(c_ptr) :: p_name, p_len

        p_name = c_null_ptr
        p_len = c_null_ptr
        if (present(name)) p_name = c_loc(c_name(1))
        if (present(len))  p_len  = c_loc(c_len)
        status = c_nc_inq_dim(ncid, dimid, p_name, p_len)
        if (status == nf90_noerr) then
            if (present(name)) call c_buf_to_f_str(c_name, name)
            if (present(len))  len = int(c_len, c_int)
        end if
    end function nf90_inquire_dimension

    function nf90_inq_dim(ncid, dimid, name, len) result(status)
        integer(c_int), intent(in) :: ncid, dimid
        character(len=*), intent(out) :: name
        integer(c_int), intent(out) :: len
        integer(c_int) :: status
        status = nf90_inquire_dimension(ncid, dimid, name=name, len=len)
    end function nf90_inq_dim

    function nf90_inq_dimname(ncid, dimid, name) result(status)
        integer(c_int), intent(in) :: ncid, dimid
        character(len=*), intent(out) :: name
        integer(c_int) :: status
        status = nf90_inquire_dimension(ncid, dimid, name=name)
    end function nf90_inq_dimname

    function nf90_inq_dimlen(ncid, dimid, len) result(status)
        integer(c_int), intent(in) :: ncid, dimid
        integer(c_int), intent(out) :: len
        integer(c_int) :: status
        status = nf90_inquire_dimension(ncid, dimid, len=len)
    end function nf90_inq_dimlen

    function nf90_def_var_scalar(ncid, name, xtype, varid) result(status)
        integer(c_int), intent(in) :: ncid, xtype
        character(len=*), intent(in) :: name
        integer(c_int), intent(out) :: varid
        integer(c_int) :: status
        status = c_nc_def_var(ncid, trim(name) // c_null_char, xtype, 0_c_int, c_null_ptr, varid)
    end function nf90_def_var_scalar

    function nf90_def_var_onedim(ncid, name, xtype, dimid, varid) result(status)
        integer(c_int), intent(in) :: ncid, xtype
        character(len=*), intent(in) :: name
        integer(c_int), intent(in), target :: dimid
        integer(c_int), intent(out) :: varid
        integer(c_int) :: status
        status = c_nc_def_var(ncid, trim(name) // c_null_char, xtype, 1_c_int, c_loc(dimid), varid)
    end function nf90_def_var_onedim

    function nf90_def_var_manydims(ncid, name, xtype, dimids, varid) result(status)
        integer(c_int), intent(in) :: ncid, xtype
        character(len=*), intent(in) :: name
        integer(c_int), intent(in) :: dimids(:)
        integer(c_int), intent(out) :: varid
        integer(c_int) :: status
        integer :: nd, i
        integer(c_int), allocatable, target :: c_dims(:)

        nd = size(dimids)
        if (nd == 0) then
            status = nf90_def_var_scalar(ncid, name, xtype, varid)
            return
        end if
        allocate(c_dims(nd))
        do i = 1, nd
            c_dims(i) = dimids(nd - i + 1)
        end do
        status = c_nc_def_var(ncid, trim(name) // c_null_char, xtype, int(nd, c_int), c_loc(c_dims(1)), varid)
        deallocate(c_dims)
    end function nf90_def_var_manydims

    function nf90_inq_varid(ncid, name, varid) result(status)
        integer(c_int), intent(in) :: ncid
        character(len=*), intent(in) :: name
        integer(c_int), intent(out) :: varid
        integer(c_int) :: status
        status = c_nc_inq_varid(ncid, trim(name) // c_null_char, varid)
    end function nf90_inq_varid

    function nf90_inquire_variable(ncid, varid, name, xtype, ndims, dimids, nAtts) result(status)
        integer(c_int), intent(in) :: ncid, varid
        character(len=*), intent(out), optional :: name
        integer(c_int), intent(out), optional, target :: xtype, ndims, nAtts
        integer(c_int), intent(out), optional :: dimids(:)
        integer(c_int) :: status
        character(kind=c_char), dimension(nf90_max_name + 1), target :: c_name
        integer(c_int), target :: c_ndims
        integer(c_int), allocatable, target :: c_dimids(:)
        type(c_ptr) :: p_name, p_xtype, p_ndims, p_dimids, p_natts
        integer :: i, nd

        p_name = c_null_ptr
        p_xtype = c_null_ptr
        p_natts = c_null_ptr
        p_dimids = c_null_ptr
        if (present(name))  p_name = c_loc(c_name(1))
        if (present(xtype)) p_xtype = c_loc(xtype)
        if (present(nAtts)) p_natts = c_loc(nAtts)
        p_ndims = c_loc(c_ndims)

        status = c_nc_inq_var(ncid, varid, c_null_ptr, c_null_ptr, p_ndims, c_null_ptr, c_null_ptr)
        if (status /= nf90_noerr) return

        nd = int(c_ndims)
        if (present(dimids) .and. nd > 0) then
            if (size(dimids) < nd) then
                status = nf90_einval
                return
            end if
            allocate(c_dimids(nd))
            p_dimids = c_loc(c_dimids(1))
        end if

        status = c_nc_inq_var(ncid, varid, p_name, p_xtype, p_ndims, p_dimids, p_natts)
        if (status == nf90_noerr) then
            if (present(name)) call c_buf_to_f_str(c_name, name)
            if (present(ndims)) ndims = c_ndims
            if (present(dimids) .and. nd > 0) then
                do i = 1, nd
                    dimids(i) = c_dimids(nd - i + 1)
                end do
            end if
        end if
        if (allocated(c_dimids)) deallocate(c_dimids)
    end function nf90_inquire_variable

    function nf90_inq_var(ncid, varid, name, xtype, ndims, dimids, natts) result(status)
        integer(c_int), intent(in) :: ncid, varid
        character(len=*), intent(out) :: name
        integer(c_int), intent(out) :: xtype, ndims, natts
        integer(c_int), intent(out) :: dimids(:)
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, name=name, xtype=xtype, ndims=ndims, dimids=dimids, nAtts=natts)
    end function nf90_inq_var

    function nf90_inq_varname(ncid, varid, name) result(status)
        integer(c_int), intent(in) :: ncid, varid
        character(len=*), intent(out) :: name
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, name=name)
    end function nf90_inq_varname

    function nf90_inq_vartype(ncid, varid, xtype) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out) :: xtype
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, xtype=xtype)
    end function nf90_inq_vartype

    function nf90_inq_varndims(ncid, varid, ndims) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out) :: ndims
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, ndims=ndims)
    end function nf90_inq_varndims

    function nf90_inq_vardimid(ncid, varid, dimids) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out) :: dimids(:)
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, dimids=dimids)
    end function nf90_inq_vardimid

    function nf90_inq_varnatts(ncid, varid, natts) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out) :: natts
        integer(c_int) :: status
        status = nf90_inquire_variable(ncid, varid, nAtts=natts)
    end function nf90_inq_varnatts

    function nf90_def_var_chunking(ncid, varid, storage, chunksizes) result(status)
        integer(c_int), intent(in) :: ncid, varid, storage
        integer(c_int), intent(in), optional :: chunksizes(:)
        integer(c_int) :: status
        integer(c_size_t), allocatable, target :: c_chunks(:)
        integer :: nd, i

        if (storage == nf90_chunked .and. present(chunksizes)) then
            nd = size(chunksizes)
            if (nd == 0) then
                status = c_nc_def_var_chunking(ncid, varid, storage, c_null_ptr)
                return
            end if
            allocate(c_chunks(nd))
            do i = 1, nd
                c_chunks(i) = int(chunksizes(nd - i + 1), c_size_t)
            end do
            status = c_nc_def_var_chunking(ncid, varid, storage, c_loc(c_chunks(1)))
            deallocate(c_chunks)
        else
            status = c_nc_def_var_chunking(ncid, varid, storage, c_null_ptr)
        end if
    end function nf90_def_var_chunking

    function nf90_inq_var_chunking(ncid, varid, storage, chunksizes) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out), target :: storage
        integer(c_int), intent(out), optional :: chunksizes(:)
        integer(c_int) :: status
        integer(c_int), target :: c_ndims
        integer(c_size_t), allocatable, target :: c_chunks(:)
        type(c_ptr) :: p_chunks
        integer :: i, nd

        p_chunks = c_null_ptr
        nd = 0
        if (present(chunksizes)) then
            status = c_nc_inq_var(ncid, varid, c_null_ptr, c_null_ptr, c_loc(c_ndims), c_null_ptr, c_null_ptr)
            if (status /= nf90_noerr) return
            nd = int(c_ndims)
            if (nd > 0) then
                if (size(chunksizes) < nd) then
                    status = nf90_einval
                    return
                end if
                allocate(c_chunks(nd))
                p_chunks = c_loc(c_chunks(1))
            end if
        end if
        status = c_nc_inq_var_chunking(ncid, varid, c_loc(storage), p_chunks)
        if (status == nf90_noerr .and. present(chunksizes) .and. storage == nf90_chunked .and. nd > 0) then
            do i = 1, nd
                chunksizes(i) = int(c_chunks(nd - i + 1), c_int)
            end do
        end if
        if (allocated(c_chunks)) deallocate(c_chunks)
    end function nf90_inq_var_chunking

    function nf90_def_var_deflate(ncid, varid, shuffle, deflate, deflate_level) result(status)
        integer(c_int), intent(in) :: ncid, varid, shuffle, deflate, deflate_level
        integer(c_int) :: status
        status = c_nc_def_var_deflate(ncid, varid, shuffle, deflate, deflate_level)
    end function nf90_def_var_deflate

    function nf90_inq_var_deflate(ncid, varid, shuffle, deflate, deflate_level) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out), target :: shuffle, deflate, deflate_level
        integer(c_int) :: status
        status = c_nc_inq_var_deflate(ncid, varid, c_loc(shuffle), c_loc(deflate), c_loc(deflate_level))
    end function nf90_inq_var_deflate

    function nf90_def_var_zstd(ncid, varid, level) result(status)
        integer(c_int), intent(in) :: ncid, varid, level
        integer(c_int) :: status
        status = c_nc_def_var_zstd(ncid, varid, level)
    end function nf90_def_var_zstd

    function nf90_inq_var_zstd(ncid, varid, hasfilter, level) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out), target :: hasfilter, level
        integer(c_int) :: status
        status = c_nc_inq_var_zstd(ncid, varid, c_loc(hasfilter), c_loc(level))
    end function nf90_inq_var_zstd

    function nf90_def_var_quantize(ncid, varid, quantize_mode, nsd) result(status)
        integer(c_int), intent(in) :: ncid, varid, quantize_mode, nsd
        integer(c_int) :: status
        status = c_nc_def_var_quantize(ncid, varid, quantize_mode, nsd)
    end function nf90_def_var_quantize

    function nf90_inq_var_quantize(ncid, varid, quantize_mode, nsd) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out), target :: quantize_mode, nsd
        integer(c_int) :: status
        status = c_nc_inq_var_quantize(ncid, varid, c_loc(quantize_mode), c_loc(nsd))
    end function nf90_inq_var_quantize

    function nf90_def_var_fletcher32(ncid, varid, fletcher32) result(status)
        integer(c_int), intent(in) :: ncid, varid, fletcher32
        integer(c_int) :: status
        status = c_nc_def_var_fletcher32(ncid, varid, fletcher32)
    end function nf90_def_var_fletcher32

    function nf90_inq_var_fletcher32(ncid, varid, fletcher32) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out), target :: fletcher32
        integer(c_int) :: status
        status = c_nc_inq_var_fletcher32(ncid, varid, c_loc(fletcher32))
    end function nf90_inq_var_fletcher32

    subroutine prepare_reversed_slice( &
        nd, val_shape, start, count, stride, c_start, c_count, c_stride, slice_shape, n_elems, ok)
        integer, intent(in) :: nd
        integer, intent(in) :: val_shape(nd)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_size_t), allocatable, intent(out) :: c_start(:), c_count(:)
        integer(c_ptrdiff_t), allocatable, intent(out) :: c_stride(:)
        integer, intent(out) :: slice_shape(nd)
        integer, intent(out) :: n_elems
        logical, intent(out) :: ok
        integer :: i, fi, st_val, cnt_val, str_val
        integer(c_int64_t) :: prod_elems

        ok = .false.
        n_elems = 0
        slice_shape = 0
        if (present(start)) then
            if (size(start) < nd) return
        end if
        if (present(count)) then
            if (size(count) < nd) return
        end if
        if (present(stride)) then
            if (size(stride) < nd) return
        end if

        prod_elems = 1_c_int64_t
        do fi = 1, nd
            if (present(start)) then
                st_val = int(start(fi))
                if (st_val < 1) return
            end if
            if (present(count)) then
                cnt_val = int(count(fi))
            else
                cnt_val = val_shape(fi)
            end if
            if (cnt_val < 0 .or. cnt_val > val_shape(fi)) return
            if (present(stride)) then
                str_val = int(stride(fi))
                if (str_val < 1) return
            end if
            slice_shape(fi) = cnt_val
            if (cnt_val == 0) then
                prod_elems = 0_c_int64_t
            else if (prod_elems > 0_c_int64_t) then
                if (prod_elems > int(huge(0), c_int64_t) / int(cnt_val, c_int64_t)) return
                prod_elems = prod_elems * int(cnt_val, c_int64_t)
            end if
        end do

        allocate(c_start(nd), c_count(nd), c_stride(nd))
        do i = 1, nd
            fi = nd - i + 1
            if (present(start)) then
                c_start(i) = int(start(fi) - 1, c_size_t)
            else
                c_start(i) = 0_c_size_t
            end if
            c_count(i) = int(slice_shape(fi), c_size_t)
            if (present(stride)) then
                c_stride(i) = int(stride(fi), c_ptrdiff_t)
            else
                c_stride(i) = 1_c_ptrdiff_t
            end if
        end do
        n_elems = int(prod_elems)
        ok = .true.
    end subroutine prepare_reversed_slice

    ! --- real(c_float) put/get ---
    function nf90_put_var_0d_real(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(in) :: values
        integer(c_int) :: status
        real(c_float), target :: buf(1)
        buf(1) = values
        status = c_nc_put_var_float(ncid, varid, c_loc(buf(1)))
    end function nf90_put_var_0d_real

    function nf90_put_var_1d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(in) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = values(1:s(1))
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_1d_real

    function nf90_put_var_2d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(in) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2)), [n_elems])
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_2d_real

    function nf90_put_var_3d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(in) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3)), [n_elems])
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_3d_real

    function nf90_put_var_4d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(in) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3), 1:s(4)), [n_elems])
            status = c_nc_put_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_4d_real

    function nf90_get_var_0d_real(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(out) :: values
        integer(c_int) :: status
        real(c_float), target :: buf(1)
        status = c_nc_get_var_float(ncid, varid, c_loc(buf(1)))
        values = buf(1)
    end function nf90_get_var_0d_real

    function nf90_get_var_1d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(inout) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) values(1:s(1)) = buf
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_1d_real

    function nf90_get_var_2d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(inout) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_2d_real

    function nf90_get_var_3d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(inout) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_3d_real

    function nf90_get_var_4d_real(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_float), intent(inout) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_float), allocatable, target :: buf(:)
        real(c_float), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_float
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_float(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3), 1:s(4)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_4d_real

    ! --- real(c_double) put/get ---
    function nf90_put_var_0d_double(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(in) :: values
        integer(c_int) :: status
        real(c_double), target :: buf(1)
        buf(1) = values
        status = c_nc_put_var_double(ncid, varid, c_loc(buf(1)))
    end function nf90_put_var_0d_double

    function nf90_put_var_1d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(in) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = values(1:s(1))
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_1d_double

    function nf90_put_var_2d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(in) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2)), [n_elems])
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_2d_double

    function nf90_put_var_3d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(in) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3)), [n_elems])
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_3d_double

    function nf90_put_var_4d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(in) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3), 1:s(4)), [n_elems])
            status = c_nc_put_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_4d_double

    function nf90_get_var_0d_double(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(out) :: values
        integer(c_int) :: status
        real(c_double), target :: buf(1)
        status = c_nc_get_var_double(ncid, varid, c_loc(buf(1)))
        values = buf(1)
    end function nf90_get_var_0d_double

    function nf90_get_var_1d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(inout) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) values(1:s(1)) = buf
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_1d_double

    function nf90_get_var_2d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(inout) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_2d_double

    function nf90_get_var_3d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(inout) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_3d_double

    function nf90_get_var_4d_double(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        real(c_double), intent(inout) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        real(c_double), allocatable, target :: buf(:)
        real(c_double), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0.0_c_double
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_double(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3), 1:s(4)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_4d_double

    ! --- integer(c_int) put/get ---
    function nf90_put_var_0d_int(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(in) :: values
        integer(c_int) :: status
        integer(c_int), target :: buf(1)
        buf(1) = values
        status = c_nc_put_var_int(ncid, varid, c_loc(buf(1)))
    end function nf90_put_var_0d_int

    function nf90_put_var_1d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(in) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = values(1:s(1))
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_1d_int

    function nf90_put_var_2d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(in) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2)), [n_elems])
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_2d_int

    function nf90_put_var_3d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(in) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3)), [n_elems])
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_3d_int

    function nf90_put_var_4d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(in) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            buf = reshape(values(1:s(1), 1:s(2), 1:s(3), 1:s(4)), [n_elems])
            status = c_nc_put_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_put_var_4d_int

    function nf90_get_var_0d_int(ncid, varid, values) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(out) :: values
        integer(c_int) :: status
        integer(c_int), target :: buf(1)
        status = c_nc_get_var_int(ncid, varid, c_loc(buf(1)))
        values = buf(1)
    end function nf90_get_var_0d_int

    function nf90_get_var_1d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(inout) :: values(:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(1), n_elems
        logical :: ok
        call prepare_reversed_slice(1, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) values(1:s(1)) = buf
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_1d_int

    function nf90_get_var_2d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(inout) :: values(:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(2), n_elems
        logical :: ok
        call prepare_reversed_slice(2, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_2d_int

    function nf90_get_var_3d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(inout) :: values(:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(3), n_elems
        logical :: ok
        call prepare_reversed_slice(3, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_3d_int

    function nf90_get_var_4d_int(ncid, varid, values, start, count, stride) result(status)
        integer(c_int), intent(in) :: ncid, varid
        integer(c_int), intent(inout) :: values(:,:,:,:)
        integer(c_int), intent(in), optional :: start(:), count(:), stride(:)
        integer(c_int) :: status
        integer(c_int), allocatable, target :: buf(:)
        integer(c_int), target :: dummy
        integer(c_size_t), allocatable, target :: cs(:), cc(:)
        integer(c_ptrdiff_t), allocatable, target :: cst(:)
        integer :: s(4), n_elems
        logical :: ok
        call prepare_reversed_slice(4, shape(values), start, count, stride, cs, cc, cst, s, n_elems, ok)
        if (.not. ok) then
            status = nf90_einval
            return
        end if
        if (n_elems == 0) then
            dummy = 0_c_int
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(dummy))
        else
            allocate(buf(n_elems))
            status = c_nc_get_vars_int(ncid, varid, c_loc(cs(1)), c_loc(cc(1)), c_loc(cst(1)), c_loc(buf(1)))
            if (status == nf90_noerr .or. status == nf90_erange) then
                values(1:s(1), 1:s(2), 1:s(3), 1:s(4)) = reshape(buf, s)
            end if
            deallocate(buf)
        end if
        deallocate(cs, cc, cst)
    end function nf90_get_var_4d_int

end module netcdf_rust_nf90
