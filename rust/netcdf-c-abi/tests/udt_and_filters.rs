//! Integration tests for NetCDF-4 user-defined types, Zstd/Fletcher-32/quantize
//! filters, generic untyped variable/attribute access, and inquiry parity.

use std::ffi::CString;
#[cfg(feature = "netcdf4")]
use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;
#[cfg(feature = "netcdf4")]
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use netcdf_c_abi::*;

struct TempNcFile {
    path: PathBuf,
}

impl TempNcFile {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("netcdf_c_abi_udt_{tag}_{}_{seq}.nc", std::process::id());
        Self {
            path: std::env::temp_dir().join(name),
        }
    }

    fn c_path(&self) -> CString {
        CString::new(self.path.to_str().expect("utf8 path")).expect("cstr path")
    }
}

impl Drop for TempNcFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(feature = "netcdf4")]
fn read_c_buf(buf: &[c_char]) -> String {
    // SAFETY: buffer was NUL-terminated by the C-ABI call under test.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_str()
        .expect("utf8 name")
        .to_owned()
}

#[cfg(feature = "netcdf4")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RecordRow {
    id: i32,
    val: f32,
    pair: [i32; 2],
}

#[cfg(feature = "netcdf4")]
#[test]
fn udt_enum_opaque_vlen_compound_roundtrip_and_inquiries() {
    let out = TempNcFile::new("udt_roundtrip");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dim_n = -1;
    let mut dim_m = -1;
    let mut grp_sub = -1;
    let mut enum_tid = -1;
    let mut opq_tid = -1;
    let mut vlen_tid = -1;
    let mut comp_tid = -1;
    let mut var_enum = -1;
    let mut var_opq = -1;
    let mut var_vlen = -1;
    let mut var_comp = -1;
    let mut var_sub_enum = -1;

    // SAFETY: all pointers reference valid local stack values and NUL-terminated C strings.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"n".as_ptr(), 3, &mut dim_n), NC_NOERR);
        assert_eq!(nc_def_dim(ncid, c"m".as_ptr(), 2, &mut dim_m), NC_NOERR);
        assert_eq!(nc_def_grp(ncid, c"sub".as_ptr(), &mut grp_sub), NC_NOERR);

        // Enum type
        assert_eq!(
            nc_def_enum(ncid, NC_BYTE, c"state_t".as_ptr(), &mut enum_tid),
            NC_NOERR
        );
        assert!(enum_tid >= NC_FIRSTUSERTYPEID);
        let off_val: i8 = 0;
        let on_val: i8 = 1;
        let err_val: i8 = 2;
        assert_eq!(
            nc_insert_enum(
                ncid,
                enum_tid,
                c"OFF".as_ptr(),
                (&off_val as *const i8).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_enum(
                ncid,
                enum_tid,
                c"ON".as_ptr(),
                (&on_val as *const i8).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_enum(
                ncid,
                enum_tid,
                c"ERR".as_ptr(),
                (&err_val as *const i8).cast::<c_void>()
            ),
            NC_NOERR
        );

        // Opaque type
        assert_eq!(
            nc_def_opaque(ncid, 4, c"tag4_t".as_ptr(), &mut opq_tid),
            NC_NOERR
        );

        // VLen type
        assert_eq!(
            nc_def_vlen(ncid, c"ivec_t".as_ptr(), NC_INT, &mut vlen_tid),
            NC_NOERR
        );

        // Compound type with scalar and array fields
        assert_eq!(
            nc_def_compound(
                ncid,
                std::mem::size_of::<RecordRow>(),
                c"rec_t".as_ptr(),
                &mut comp_tid
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_compound(
                ncid,
                comp_tid,
                c"id".as_ptr(),
                std::mem::offset_of!(RecordRow, id),
                NC_INT
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_compound(
                ncid,
                comp_tid,
                c"val".as_ptr(),
                std::mem::offset_of!(RecordRow, val),
                NC_FLOAT
            ),
            NC_NOERR
        );
        let arr_dims = [2_i32];
        assert_eq!(
            nc_insert_array_compound(
                ncid,
                comp_tid,
                c"pair".as_ptr(),
                std::mem::offset_of!(RecordRow, pair),
                NC_INT,
                1,
                arr_dims.as_ptr()
            ),
            NC_NOERR
        );

        // Define UDT variables & attributes
        assert_eq!(
            nc_def_var(ncid, c"state".as_ptr(), enum_tid, 1, &dim_n, &mut var_enum),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"blob".as_ptr(), opq_tid, 1, &dim_m, &mut var_opq),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"ragged".as_ptr(), vlen_tid, 1, &dim_n, &mut var_vlen),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(
                ncid,
                c"records".as_ptr(),
                comp_tid,
                1,
                &dim_m,
                &mut var_comp
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(
                grp_sub,
                c"sub_state".as_ptr(),
                enum_tid,
                1,
                &dim_m,
                &mut var_sub_enum
            ),
            NC_NOERR
        );

        let att_opq = [0xAA_u8, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            nc_put_att(
                ncid,
                NC_GLOBAL,
                c"magic".as_ptr(),
                opq_tid,
                1,
                att_opq.as_ptr().cast::<c_void>()
            ),
            NC_NOERR
        );

        // Define-mode type inquiries
        let mut ntypes = 0;
        let mut tids = [0_i32; 8];
        assert_eq!(
            nc_inq_typeids(ncid, &mut ntypes, tids.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(ntypes, 4);

        let mut found_tid = -1;
        assert_eq!(
            nc_inq_typeid(ncid, c"rec_t".as_ptr(), &mut found_tid),
            NC_NOERR
        );
        assert_eq!(found_tid, comp_tid);
        assert_eq!(
            nc_inq_typeid(grp_sub, c"/rec_t".as_ptr(), &mut found_tid),
            NC_NOERR
        );
        assert_eq!(found_tid, comp_tid);

        assert_eq!(nc_enddef(ncid), NC_NOERR);

        // Write via generic nc_put_var / nc_put_vara / nc_put_var1
        let e_in: [i8; 2] = [0, 1];
        let start_0 = [0usize];
        let count_2 = [2usize];
        assert_eq!(
            nc_put_vara(
                ncid,
                var_enum,
                start_0.as_ptr(),
                count_2.as_ptr(),
                e_in.as_ptr().cast::<c_void>()
            ),
            NC_NOERR
        );
        let idx_2 = [2usize];
        let e_one: i8 = 2;
        assert_eq!(
            nc_put_var1(
                ncid,
                var_enum,
                idx_2.as_ptr(),
                (&e_one as *const i8).cast::<c_void>()
            ),
            NC_NOERR
        );

        let o_in: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            nc_put_var(ncid, var_opq, o_in.as_ptr().cast::<c_void>()),
            NC_NOERR
        );

        let mut v0 = [10_i32, 20];
        let mut v2 = [30_i32, 40, 50];
        let vl_in = [
            nc_vlen_t {
                len: 2,
                p: v0.as_mut_ptr().cast::<c_void>(),
            },
            nc_vlen_t {
                len: 0,
                p: ptr::null_mut(),
            },
            nc_vlen_t {
                len: 3,
                p: v2.as_mut_ptr().cast::<c_void>(),
            },
        ];
        assert_eq!(
            nc_put_var(ncid, var_vlen, vl_in.as_ptr().cast::<c_void>()),
            NC_NOERR
        );

        let c_in = [
            RecordRow {
                id: 7,
                val: 1.25,
                pair: [11, 12],
            },
            RecordRow {
                id: 9,
                val: -2.5,
                pair: [21, 22],
            },
        ];
        assert_eq!(
            nc_put_var(ncid, var_comp, c_in.as_ptr().cast::<c_void>()),
            NC_NOERR
        );
        let sub_e: [i8; 2] = [2, 0];
        assert_eq!(
            nc_put_var(grp_sub, var_sub_enum, sub_e.as_ptr().cast::<c_void>()),
            NC_NOERR
        );
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    // Re-open with netcdf-reader directly to confirm HDF5 parity
    let nc_file = netcdf_reader::NcFile::open(&out.path).expect("netcdf-reader open");
    let committed = nc_file.group_committed_types("").expect("committed types");
    assert_eq!(committed.len(), 4);
    let read_comp = nc_file
        .read_variable_user_defined("records")
        .expect("read records");
    assert_eq!(read_comp.len(), 2);
    drop(nc_file);

    // Re-open via C ABI and verify all UDT inquiries and generic readers
    let mut rncid = -1;
    // SAFETY: valid C strings and properly sized buffers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_NOWRITE, &mut rncid), NC_NOERR);
        let mut ntypes = 0;
        let mut tids = [0_i32; 8];
        assert_eq!(
            nc_inq_typeids(rncid, &mut ntypes, tids.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(ntypes, 4);

        let mut enum_id = -1;
        assert_eq!(
            nc_inq_typeid(rncid, c"state_t".as_ptr(), &mut enum_id),
            NC_NOERR
        );
        let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
        let mut size = 0usize;
        let mut base_tid = -1;
        let mut nfields = 0usize;
        let mut class = -1;
        assert_eq!(
            nc_inq_user_type(
                rncid,
                enum_id,
                name_buf.as_mut_ptr(),
                &mut size,
                &mut base_tid,
                &mut nfields,
                &mut class
            ),
            NC_NOERR
        );
        assert_eq!(read_c_buf(&name_buf), "state_t");
        assert_eq!(size, 1);
        assert_eq!(base_tid, NC_BYTE);
        assert_eq!(nfields, 3);
        assert_eq!(class, NC_ENUM);

        let mut eb = -1;
        let mut esz = 0usize;
        let mut emem = 0usize;
        assert_eq!(
            nc_inq_enum(
                rncid,
                enum_id,
                name_buf.as_mut_ptr(),
                &mut eb,
                &mut esz,
                &mut emem
            ),
            NC_NOERR
        );
        assert_eq!((eb, esz, emem), (NC_BYTE, 1, 3));
        let mut mval = 0_i8;
        assert_eq!(
            nc_inq_enum_member(
                rncid,
                enum_id,
                1,
                name_buf.as_mut_ptr(),
                (&mut mval as *mut i8).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(read_c_buf(&name_buf), "ON");
        assert_eq!(mval, 1);
        assert_eq!(
            nc_inq_enum_ident(rncid, enum_id, 2, name_buf.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(read_c_buf(&name_buf), "ERR");

        // Compound inquiries
        let mut comp_id = -1;
        assert_eq!(
            nc_inq_typeid(rncid, c"rec_t".as_ptr(), &mut comp_id),
            NC_NOERR
        );
        let mut csize = 0usize;
        let mut cnfields = 0usize;
        assert_eq!(
            nc_inq_compound(
                rncid,
                comp_id,
                name_buf.as_mut_ptr(),
                &mut csize,
                &mut cnfields
            ),
            NC_NOERR
        );
        assert_eq!(csize, std::mem::size_of::<RecordRow>());
        assert_eq!(cnfields, 3);
        let mut csize2 = 0usize;
        let mut cnfields2 = 0usize;
        assert_eq!(nc_inq_compound_size(rncid, comp_id, &mut csize2), NC_NOERR);
        assert_eq!(
            nc_inq_compound_nfields(rncid, comp_id, &mut cnfields2),
            NC_NOERR
        );
        assert_eq!((csize2, cnfields2), (csize, 3));

        let mut foff = 0usize;
        let mut ftid = -1;
        let mut fndims = -1;
        let mut fdims = [0_i32; 4];
        assert_eq!(
            nc_inq_compound_field(
                rncid,
                comp_id,
                2,
                name_buf.as_mut_ptr(),
                &mut foff,
                &mut ftid,
                &mut fndims,
                fdims.as_mut_ptr()
            ),
            NC_NOERR
        );
        assert_eq!(read_c_buf(&name_buf), "pair");
        assert_eq!(foff, std::mem::offset_of!(RecordRow, pair));
        assert_eq!(ftid, NC_INT);
        assert_eq!(fndims, 1);
        assert_eq!(fdims[0], 2);

        let mut fn2 = [0 as c_char; NC_MAX_NAME + 1];
        let mut foff2 = 0usize;
        let mut ftid2 = -1;
        let mut fndims2 = -1;
        let mut fdims2 = [0_i32; 4];
        assert_eq!(
            nc_inq_compound_fieldname(rncid, comp_id, 1, fn2.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(read_c_buf(&fn2), "val");
        assert_eq!(
            nc_inq_compound_fieldoffset(rncid, comp_id, 1, &mut foff2),
            NC_NOERR
        );
        assert_eq!(foff2, std::mem::offset_of!(RecordRow, val));
        assert_eq!(
            nc_inq_compound_fieldtype(rncid, comp_id, 1, &mut ftid2),
            NC_NOERR
        );
        assert_eq!(ftid2, NC_FLOAT);
        assert_eq!(
            nc_inq_compound_fieldndims(rncid, comp_id, 2, &mut fndims2),
            NC_NOERR
        );
        assert_eq!(fndims2, 1);
        assert_eq!(
            nc_inq_compound_fielddim_sizes(rncid, comp_id, 2, fdims2.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(fdims2[0], 2);

        // VLen & Opaque inquiries + nc_inq_type
        let mut vlen_id = -1;
        let mut opq_id = -1;
        assert_eq!(
            nc_inq_typeid(rncid, c"ivec_t".as_ptr(), &mut vlen_id),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_typeid(rncid, c"tag4_t".as_ptr(), &mut opq_id),
            NC_NOERR
        );
        let mut vdatum = 0usize;
        let mut vbase = -1;
        assert_eq!(
            nc_inq_vlen(
                rncid,
                vlen_id,
                name_buf.as_mut_ptr(),
                &mut vdatum,
                &mut vbase
            ),
            NC_NOERR
        );
        assert_eq!(vdatum, std::mem::size_of::<nc_vlen_t>());
        assert_eq!(vbase, NC_INT);

        let mut osize = 0usize;
        assert_eq!(
            nc_inq_opaque(rncid, opq_id, name_buf.as_mut_ptr(), &mut osize),
            NC_NOERR
        );
        assert_eq!(osize, 4);

        let mut tsize = 0usize;
        assert_eq!(
            nc_inq_type(rncid, NC_DOUBLE, name_buf.as_mut_ptr(), &mut tsize),
            NC_NOERR
        );
        assert_eq!((read_c_buf(&name_buf), tsize), ("double".to_owned(), 8));

        // Read variables & attributes back via generic nc_get_var / nc_get_vara / nc_get_att
        let mut re_vid = -1;
        let mut ro_vid = -1;
        let mut rv_vid = -1;
        let mut rc_vid = -1;
        assert_eq!(
            nc_inq_varid(rncid, c"state".as_ptr(), &mut re_vid),
            NC_NOERR
        );
        assert_eq!(nc_inq_varid(rncid, c"blob".as_ptr(), &mut ro_vid), NC_NOERR);
        assert_eq!(
            nc_inq_varid(rncid, c"ragged".as_ptr(), &mut rv_vid),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_varid(rncid, c"records".as_ptr(), &mut rc_vid),
            NC_NOERR
        );

        let mut got_vtype = -1;
        assert_eq!(nc_inq_vartype(rncid, re_vid, &mut got_vtype), NC_NOERR);
        assert_eq!(got_vtype, enum_id);

        let mut e_out = [-1_i8; 3];
        assert_eq!(
            nc_get_var(rncid, re_vid, e_out.as_mut_ptr().cast::<c_void>()),
            NC_NOERR
        );
        assert_eq!(e_out, [0, 1, 2]);

        let mut o_out = [0_u8; 4];
        let o_start = [1usize];
        let o_count = [1usize];
        assert_eq!(
            nc_get_vara(
                rncid,
                ro_vid,
                o_start.as_ptr(),
                o_count.as_ptr(),
                o_out.as_mut_ptr().cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(o_out, [5, 6, 7, 8]);

        let mut vl_out = [nc_vlen_t {
            len: 0,
            p: ptr::null_mut(),
        }; 3];
        assert_eq!(
            nc_get_var(rncid, rv_vid, vl_out.as_mut_ptr().cast::<c_void>()),
            NC_NOERR
        );
        assert_eq!(vl_out[0].len, 2);
        assert_eq!(
            std::slice::from_raw_parts(vl_out[0].p.cast::<i32>(), 2),
            &[10, 20]
        );
        assert_eq!(vl_out[1].len, 0);
        assert!(vl_out[1].p.is_null());
        assert_eq!(vl_out[2].len, 3);
        assert_eq!(
            std::slice::from_raw_parts(vl_out[2].p.cast::<i32>(), 3),
            &[30, 40, 50]
        );
        assert_eq!(nc_free_vlen(&mut vl_out[0]), NC_NOERR);
        assert_eq!(nc_free_vlens(2, vl_out[1..].as_mut_ptr()), NC_NOERR);

        let mut c_out = [RecordRow {
            id: 0,
            val: 0.0,
            pair: [0, 0],
        }; 2];
        assert_eq!(
            nc_get_var(rncid, rc_vid, c_out.as_mut_ptr().cast::<c_void>()),
            NC_NOERR
        );
        assert_eq!(
            c_out,
            [
                RecordRow {
                    id: 7,
                    val: 1.25,
                    pair: [11, 12]
                },
                RecordRow {
                    id: 9,
                    val: -2.5,
                    pair: [21, 22]
                }
            ]
        );

        let mut got_att = [0_u8; 4];
        assert_eq!(
            nc_get_att(
                rncid,
                NC_GLOBAL,
                c"magic".as_ptr(),
                got_att.as_mut_ptr().cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(got_att, [0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(nc_close(rncid), NC_NOERR);
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn filters_zstd_quantize_fletcher32_and_inquiry_parity() {
    let out = TempNcFile::new("filters_quantize");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dim_t = -1;
    let mut dim_x = -1;
    let mut grp_sub = -1;
    let mut v_bg = -1;
    let mut v_gbr = -1;
    let mut v_br = -1;
    let mut v_none = -1;

    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"t".as_ptr(), 0, &mut dim_t), NC_NOERR);
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 8, &mut dim_x), NC_NOERR);
        assert_eq!(nc_def_grp(ncid, c"sub".as_ptr(), &mut grp_sub), NC_NOERR);

        assert_eq!(
            nc_def_var(ncid, c"bg".as_ptr(), NC_FLOAT, 1, &dim_x, &mut v_bg),
            NC_NOERR
        );
        let c1 = [4usize];
        assert_eq!(
            nc_def_var_chunking(ncid, v_bg, NC_CHUNKED, c1.as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_def_var_zstd(ncid, v_bg, 3), NC_NOERR);
        assert_eq!(
            nc_def_var_quantize(ncid, v_bg, NC_QUANTIZE_BITGROOM, 3),
            NC_NOERR
        );
        assert_eq!(nc_def_var_fletcher32(ncid, v_bg, NC_FLETCHER32), NC_NOERR);

        assert_eq!(
            nc_def_var(ncid, c"gbr".as_ptr(), NC_DOUBLE, 1, &dim_x, &mut v_gbr),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var_quantize(ncid, v_gbr, NC_QUANTIZE_GRANULARBR, 5),
            NC_NOERR
        );

        assert_eq!(
            nc_def_var(ncid, c"br".as_ptr(), NC_FLOAT, 1, &dim_x, &mut v_br),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var_quantize(ncid, v_br, NC_QUANTIZE_BITROUND, 10),
            NC_NOERR
        );
        assert_eq!(nc_def_var_endian(ncid, v_br, NC_ENDIAN_BIG), NC_NOERR);

        assert_eq!(
            nc_def_var(grp_sub, c"plain".as_ptr(), NC_INT, 1, &dim_x, &mut v_none),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var_quantize(grp_sub, v_none, NC_QUANTIZE_BITGROOM, 3),
            NC_EINVAL
        );

        // Group & schema inquiry parity on WriteSession
        let mut gname = [0 as c_char; NC_MAX_NAME + 1];
        let mut glen = 0usize;
        let mut parent = -1;
        assert_eq!(nc_inq_grpname(grp_sub, gname.as_mut_ptr()), NC_NOERR);
        assert_eq!(read_c_buf(&gname), "sub");
        assert_eq!(nc_inq_grpname_len(grp_sub, &mut glen), NC_NOERR);
        assert_eq!(glen, 4);
        assert_eq!(
            nc_inq_grpname_full(grp_sub, &mut glen, gname.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((glen, read_c_buf(&gname)), (4, "/sub".to_owned()));
        assert_eq!(nc_inq_grp_parent(grp_sub, &mut parent), NC_NOERR);
        assert_eq!(parent, ncid);
        assert_eq!(nc_inq_grp_parent(ncid, &mut parent), NC_ENOGRP);

        let mut nd = 0;
        let mut dids = [-1_i32; 4];
        assert_eq!(
            nc_inq_dimids(grp_sub, &mut nd, dids.as_mut_ptr(), 1),
            NC_NOERR
        );
        assert_eq!(nd, 2);
        let mut nunlim = 0;
        let mut uids = [-1_i32; 2];
        assert_eq!(
            nc_inq_unlimdims(grp_sub, &mut nunlim, uids.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((nunlim, uids[0]), (1, dim_t));

        assert_eq!(nc_enddef(ncid), NC_NOERR);

        let fvals: [f32; 8] = [1.12345, 2.23456, 3.34567, 4.45678, 5.5, 6.6, 7.7, 8.8];
        let dvals: [f64; 8] = [10.1234567, 20.234, 30.345, 40.456, 50.5, 60.6, 70.7, 80.8];
        let ivals: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(nc_put_var_float(ncid, v_bg, fvals.as_ptr()), NC_NOERR);
        assert_eq!(nc_put_var_double(ncid, v_gbr, dvals.as_ptr()), NC_NOERR);
        assert_eq!(nc_put_var_float(ncid, v_br, fvals.as_ptr()), NC_NOERR);
        assert_eq!(nc_put_var_int(grp_sub, v_none, ivals.as_ptr()), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    // Re-open and verify persisted filters, quantize metadata, endianness, and nc_get_var1_*
    let mut rncid = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_NOWRITE, &mut rncid), NC_NOERR);
        let mut rv_bg = -1;
        let mut rv_gbr = -1;
        let mut rv_br = -1;
        let mut r_sub = -1;
        let mut rv_plain = -1;
        assert_eq!(nc_inq_varid(rncid, c"bg".as_ptr(), &mut rv_bg), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"gbr".as_ptr(), &mut rv_gbr), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"br".as_ptr(), &mut rv_br), NC_NOERR);
        assert_eq!(nc_inq_ncid(rncid, c"sub".as_ptr(), &mut r_sub), NC_NOERR);
        assert_eq!(
            nc_inq_varid(r_sub, c"plain".as_ptr(), &mut rv_plain),
            NC_NOERR
        );

        let mut has_z = 0;
        let mut z_lvl = 0;
        let mut q_mode = 0;
        let mut q_nsd = 0;
        let mut fletch = 0;
        assert_eq!(
            nc_inq_var_zstd(rncid, rv_bg, &mut has_z, &mut z_lvl),
            NC_NOERR
        );
        assert_eq!((has_z, z_lvl), (1, 3));
        assert_eq!(
            nc_inq_var_quantize(rncid, rv_bg, &mut q_mode, &mut q_nsd),
            NC_NOERR
        );
        assert_eq!((q_mode, q_nsd), (NC_QUANTIZE_BITGROOM, 3));
        assert_eq!(nc_inq_var_fletcher32(rncid, rv_bg, &mut fletch), NC_NOERR);
        assert_eq!(fletch, NC_FLETCHER32);

        assert_eq!(
            nc_inq_var_quantize(rncid, rv_gbr, &mut q_mode, &mut q_nsd),
            NC_NOERR
        );
        assert_eq!((q_mode, q_nsd), (NC_QUANTIZE_GRANULARBR, 5));

        assert_eq!(
            nc_inq_var_quantize(rncid, rv_br, &mut q_mode, &mut q_nsd),
            NC_NOERR
        );
        assert_eq!((q_mode, q_nsd), (NC_QUANTIZE_BITROUND, 10));
        let mut end = -1;
        assert_eq!(nc_inq_var_endian(rncid, rv_br, &mut end), NC_NOERR);
        assert_eq!(end, NC_ENDIAN_BIG);

        assert_eq!(
            nc_inq_var_zstd(r_sub, rv_plain, &mut has_z, &mut z_lvl),
            NC_NOERR
        );
        assert_eq!((has_z, z_lvl), (0, 0));
        assert_eq!(
            nc_inq_var_fletcher32(r_sub, rv_plain, &mut fletch),
            NC_NOERR
        );
        assert_eq!(fletch, NC_NOCHECKSUM);

        let idx = [3usize];
        let mut one_i = 0_i32;
        assert_eq!(
            nc_get_var1_int(r_sub, rv_plain, idx.as_ptr(), &mut one_i),
            NC_NOERR
        );
        assert_eq!(one_i, 4);

        let mut vids = [-1_i32; 4];
        let mut nvars = 0;
        assert_eq!(
            nc_inq_varids(rncid, &mut nvars, vids.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((nvars, vids[0], vids[1], vids[2]), (3, 0, 1, 2));
        assert_eq!(nc_close(rncid), NC_NOERR);
    }
}

#[test]
fn classic_rejects_udt_and_nc4_filters() {
    let out = TempNcFile::new("classic_reject");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dim = -1;
    let mut var = -1;
    let mut tid = -1;

    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_create(cpath.as_ptr(), NC_CLOBBER, &mut ncid), NC_NOERR);
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 4, &mut dim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_FLOAT, 1, &dim, &mut var),
            NC_NOERR
        );
        assert_eq!(
            nc_def_enum(ncid, NC_INT, c"e".as_ptr(), &mut tid),
            NC_ENOTNC4
        );
        assert_eq!(nc_def_opaque(ncid, 4, c"o".as_ptr(), &mut tid), NC_ENOTNC4);
        assert_eq!(
            nc_def_vlen(ncid, c"vl".as_ptr(), NC_INT, &mut tid),
            NC_ENOTNC4
        );
        assert_eq!(
            nc_def_compound(ncid, 8, c"c".as_ptr(), &mut tid),
            NC_ENOTNC4
        );
        assert_eq!(nc_def_var_zstd(ncid, var, 3), NC_ENOTNC4);
        assert_eq!(
            nc_def_var_quantize(ncid, var, NC_QUANTIZE_BITGROOM, 3),
            NC_ENOTNC4
        );
        assert_eq!(nc_def_var_fletcher32(ncid, var, NC_FLETCHER32), NC_ENOTNC4);
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        let data = [1.0_f32, 2.0, 3.0, 4.0];
        assert_eq!(nc_put_var_float(ncid, var, data.as_ptr()), NC_NOERR);
        let mut classic_end = -1;
        assert_eq!(nc_inq_var_endian(ncid, var, &mut classic_end), NC_NOERR);
        assert_eq!(classic_end, NC_ENDIAN_BIG);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn udt_validation_and_pending_var_endian_defaults() {
    let out = TempNcFile::new("udt_val_endian");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dim = -1;
    let mut var = -1;
    let mut vlen_int = -1;
    let mut bad_tid = -1;
    let mut comp_id = -1;

    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 3, &mut dim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_INT, 1, &dim, &mut var),
            NC_NOERR
        );
        // Unconfigured NC4 variable reports NC_ENDIAN_NATIVE.
        let mut end = -1;
        assert_eq!(nc_inq_var_endian(ncid, var, &mut end), NC_NOERR);
        assert_eq!(end, NC_ENDIAN_NATIVE);

        // VLen of NC_STRING and nested VLen<VLen<int>> are rejected at definition time.
        assert_eq!(
            nc_def_vlen(ncid, c"vl_str".as_ptr(), NC_STRING, &mut bad_tid),
            NC_EBADTYPE
        );
        assert_eq!(
            nc_def_vlen(ncid, c"vl_i".as_ptr(), NC_INT, &mut vlen_int),
            NC_NOERR
        );
        assert_eq!(
            nc_def_vlen(ncid, c"vl_nested".as_ptr(), vlen_int, &mut bad_tid),
            NC_EBADTYPE
        );

        // Compound fields of NC_STRING or NC_VLEN (scalar or array) are rejected at insert time.
        assert_eq!(
            nc_def_compound(ncid, 32, c"c_bad".as_ptr(), &mut comp_id),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_compound(ncid, comp_id, c"s".as_ptr(), 0, NC_STRING),
            NC_EBADTYPE
        );
        assert_eq!(
            nc_insert_compound(ncid, comp_id, c"vl".as_ptr(), 0, vlen_int),
            NC_EBADTYPE
        );
        let arr_dims = [2_i32];
        assert_eq!(
            nc_insert_array_compound(
                ncid,
                comp_id,
                c"vl_arr".as_ptr(),
                0,
                vlen_int,
                1,
                arr_dims.as_ptr(),
            ),
            NC_EBADTYPE
        );
        // Compound remains valid after rejected inserts; add a valid primitive field before close.
        assert_eq!(
            nc_insert_compound(ncid, comp_id, c"ok".as_ptr(), 0, NC_INT),
            NC_NOERR
        );

        assert_eq!(nc_enddef(ncid), NC_NOERR);
        let vals = [1_i32, 2, 3];
        assert_eq!(nc_put_var_int(ncid, var, vals.as_ptr()), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);

        // Open NC_WRITE, define a pending variable, and confirm NC_ENDIAN_NATIVE default.
        let mut encid = -1;
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut encid), NC_NOERR);
        assert_eq!(nc_redef(encid), NC_NOERR);
        let mut edim = -1;
        assert_eq!(nc_inq_dimid(encid, c"x".as_ptr(), &mut edim), NC_NOERR);
        let mut pvar = -1;
        assert_eq!(
            nc_def_var(encid, c"pending_v".as_ptr(), NC_INT, 1, &edim, &mut pvar),
            NC_NOERR
        );
        let mut pend_end = -1;
        assert_eq!(nc_inq_var_endian(encid, pvar, &mut pend_end), NC_NOERR);
        assert_eq!(pend_end, NC_ENDIAN_NATIVE);
        assert_eq!(nc_def_var_endian(encid, pvar, NC_ENDIAN_BIG), NC_NOERR);
        assert_eq!(nc_inq_var_endian(encid, pvar, &mut pend_end), NC_NOERR);
        assert_eq!(pend_end, NC_ENDIAN_BIG);
        assert_eq!(nc_enddef(encid), NC_NOERR);
        assert_eq!(nc_put_var_int(encid, pvar, vals.as_ptr()), NC_NOERR);
        assert_eq!(nc_close(encid), NC_NOERR);
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn udt_def_var_fill_and_late_fill_guard() {
    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct Pair {
        a: i32,
        b: f64,
        arr: [i32; 2],
    }

    let out = TempNcFile::new("udt_def_fill");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dim = -1;
    let mut enum_tid = -1;
    let mut comp_tid = -1;
    let mut opq_tid = -1;
    let mut v_enum = -1;
    let mut v_comp = -1;
    let mut v_opq = -1;

    // SAFETY: valid C strings and stack pointers matching the defined UDT sizes.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"n".as_ptr(), 3, &mut dim), NC_NOERR);

        // Enum
        assert_eq!(
            nc_def_enum(ncid, NC_INT, c"e_t".as_ptr(), &mut enum_tid),
            NC_NOERR
        );
        let m0 = 0_i32;
        let m7 = 7_i32;
        assert_eq!(
            nc_insert_enum(ncid, enum_tid, c"NONE".as_ptr(), (&m0 as *const i32).cast()),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_enum(
                ncid,
                enum_tid,
                c"SEVEN".as_ptr(),
                (&m7 as *const i32).cast()
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"ve".as_ptr(), enum_tid, 1, &dim, &mut v_enum),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var_fill(ncid, v_enum, NC_FILL, (&m7 as *const i32).cast()),
            NC_NOERR
        );

        // Compound
        assert_eq!(
            nc_def_compound(
                ncid,
                std::mem::size_of::<Pair>(),
                c"pair_t".as_ptr(),
                &mut comp_tid
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_compound(
                ncid,
                comp_tid,
                c"a".as_ptr(),
                std::mem::offset_of!(Pair, a),
                NC_INT
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_insert_compound(
                ncid,
                comp_tid,
                c"b".as_ptr(),
                std::mem::offset_of!(Pair, b),
                NC_DOUBLE
            ),
            NC_NOERR
        );
        let arr_dims = [2_i32];
        assert_eq!(
            nc_insert_array_compound(
                ncid,
                comp_tid,
                c"arr".as_ptr(),
                std::mem::offset_of!(Pair, arr),
                NC_INT,
                1,
                arr_dims.as_ptr(),
            ),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"vc".as_ptr(), comp_tid, 1, &dim, &mut v_comp),
            NC_NOERR
        );
        let fill_pair = Pair {
            a: -42,
            b: 3.25,
            arr: [11, 22],
        };
        assert_eq!(
            nc_def_var_fill(ncid, v_comp, NC_FILL, (&fill_pair as *const Pair).cast()),
            NC_NOERR
        );

        // Opaque
        assert_eq!(
            nc_def_opaque(ncid, 4, c"opq4_t".as_ptr(), &mut opq_tid),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"vo".as_ptr(), opq_tid, 1, &dim, &mut v_opq),
            NC_NOERR
        );
        let fill_opq = [0xAA_u8, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            nc_def_var_fill(ncid, v_opq, NC_FILL, fill_opq.as_ptr().cast()),
            NC_NOERR
        );

        // Verify nc_inq_var_fill matches every configured UDT fill value.
        let mut nf = -1;
        let mut got_e = 0_i32;
        assert_eq!(
            nc_inq_var_fill(ncid, v_enum, &mut nf, (&mut got_e as *mut i32).cast()),
            NC_NOERR
        );
        assert_eq!(nf, 0);
        assert_eq!(got_e, 7);

        let mut got_c = Pair {
            a: 0,
            b: 0.0,
            arr: [0, 0],
        };
        assert_eq!(
            nc_inq_var_fill(ncid, v_comp, &mut nf, (&mut got_c as *mut Pair).cast()),
            NC_NOERR
        );
        assert_eq!(got_c, fill_pair);

        let mut got_o = [0_u8; 4];
        assert_eq!(
            nc_inq_var_fill(ncid, v_opq, &mut nf, got_o.as_mut_ptr().cast()),
            NC_NOERR
        );
        assert_eq!(got_o, fill_opq);

        // Write one element to v_enum, then late _FillValue via nc_put_att or nc_def_var_fill must fail.
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        let idx0 = [0_usize];
        let cnt1 = [1_usize];
        assert_eq!(
            nc_put_vara(
                ncid,
                v_enum,
                idx0.as_ptr(),
                cnt1.as_ptr(),
                (&m0 as *const i32).cast()
            ),
            NC_NOERR
        );
        assert_eq!(nc_redef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_att(
                ncid,
                v_enum,
                c"_FillValue".as_ptr(),
                enum_tid,
                1,
                (&m0 as *const i32).cast()
            ),
            NC_EINVAL
        );
        assert_eq!(
            nc_def_var_fill(ncid, v_enum, NC_FILL, (&m0 as *const i32).cast()),
            NC_EINVAL
        );
        assert_eq!(nc_close(ncid), NC_NOERR);
    }
}
