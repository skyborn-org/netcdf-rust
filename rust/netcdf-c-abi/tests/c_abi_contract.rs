//! Integration tests exercising the `netcdf-c-abi` `extern "C"` contract across
//! Classic (CDF-1/2/5) and NetCDF-4 files, type conversions, pointer validation,
//! and concurrent multi-threaded handle access.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use netcdf_c_abi::*;
use netcdf_core::NcAttrValue;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

struct TempFixture {
    path: PathBuf,
}

impl TempFixture {
    fn write(tag: &str, bytes: &[u8]) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("netcdf_c_abi_{tag}_{}_{seq}.nc", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).expect("write fixture");
        Self { path }
    }

    fn c_path(&self) -> CString {
        CString::new(self.path.to_str().expect("utf8 path")).expect("cstr path")
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn open_ro(path: &Path) -> c_int {
    let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
    let mut ncid = 0;
    // SAFETY: `cpath` is valid NUL-terminated and `ncid` is valid stack storage.
    let status = unsafe { nc_open(cpath.as_ptr(), NC_NOWRITE, &mut ncid) };
    assert_eq!(status, NC_NOERR, "nc_open failed for {}", path.display());
    ncid
}

fn read_name_buf(buf: &[c_char]) -> String {
    // SAFETY: `buf` was NUL-terminated by the C-ABI call under test.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_str()
        .expect("utf8 name")
        .to_owned()
}

fn build_classic_fixture(format: NcWriteFormat) -> Vec<u8> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time").expect("time dim");
    let x = b.add_dimension("x", 4).expect("x dim");
    b.add_attribute("title", NcAttrValue::Chars("classic-demo".into()))
        .expect("title attr");
    b.add_attribute("scale", NcAttrValue::Doubles(vec![1.5, -2.5]))
        .expect("scale attr");

    let v_f64 = b.add_variable::<f64>("temp", &[time, x]).expect("temp var");
    b.add_variable_attribute(v_f64, "units", NcAttrValue::Chars("K".into()))
        .expect("units attr");
    b.set_variable_fill_value(v_f64, -999.0_f64)
        .expect("temp fill");
    b.write_variable(
        v_f64,
        &[
            10.0_f64, 20.5, 30.25, 40.75, 50.0, 60.5, 70.25, 80.75, 90.0, 100.5, 110.25, 120.75,
        ],
    )
    .expect("write temp");

    let v_i16 = b.add_variable::<i16>("counts", &[x]).expect("counts var");
    b.write_variable(v_i16, &[1_i16, -2, 300, 4000])
        .expect("write counts");

    let v_i8 = b.add_variable::<i8>("flags", &[x]).expect("flags var");
    b.write_variable(v_i8, &[-5_i8, 0, 7, 127])
        .expect("write flags");

    let v_char = b.add_char_variable("label", &[x]).expect("label var");
    b.write_char_variable(v_char, b"ABCD").expect("write label");

    let v_scalar = b.add_variable::<f32>("scalar_v", &[]).expect("scalar var");
    b.write_variable(v_scalar, &[3.25_f32])
        .expect("write scalar");

    if matches!(format, NcWriteFormat::Cdf5) {
        let v_u8 = b.add_variable::<u8>("ub", &[x]).expect("ub var");
        b.write_variable(v_u8, &[0_u8, 12, 200, 255])
            .expect("write ub");
        let v_u16 = b.add_variable::<u16>("us", &[x]).expect("us var");
        b.write_variable(v_u16, &[0_u16, 100, 40000, 65000])
            .expect("write us");
        let v_u32 = b.add_variable::<u32>("ui", &[x]).expect("ui var");
        b.write_variable(v_u32, &[0_u32, 42, 3_000_000_000, 4_000_000_000])
            .expect("write ui");
        let v_i64 = b.add_variable::<i64>("i64v", &[x]).expect("i64v var");
        b.write_variable(v_i64, &[-10_i64, 0, 10, 1_000_000_000_000])
            .expect("write i64v");
        let v_u64 = b.add_variable::<u64>("u64v", &[x]).expect("u64v var");
        b.write_variable(v_u64, &[0_u64, 1, 99, 10_000_000_000_000])
            .expect("write u64v");
    }

    let (_, bytes) = b
        .to_vec(NcWriteOptions { format })
        .expect("encode classic fixture");
    bytes
}

fn build_nc4_fixture() -> Vec<u8> {
    let mut b = NcFileBuilder::new();
    let time = b.add_dimension("time", 4).expect("time dim");
    let x = b.add_dimension("x", 6).expect("x dim");
    let sdim = b.add_dimension("sdim", 3).expect("sdim");

    b.add_attribute(
        "tags",
        NcAttrValue::Strings(vec!["alpha".into(), "beta".into()]),
    )
    .expect("tags attr");
    b.add_group_attribute("sub", "note", NcAttrValue::Chars("nested".into()))
        .expect("sub note");

    let v_chunk = b
        .add_variable::<f32>("field", &[time, x])
        .expect("field var");
    b.set_variable_chunking(v_chunk, &[2, 3])
        .expect("set chunking");
    b.set_variable_deflate(v_chunk, Some(4), true)
        .expect("set deflate");
    b.set_variable_no_fill(v_chunk, true).expect("set no fill");
    let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.5).collect();
    b.write_variable(v_chunk, &data).expect("write field");

    let v_str = b.add_string_variable("names", &[sdim]).expect("names var");
    b.write_string_variable(v_str, &["one", "two", "three"])
        .expect("write names");

    let v_nested = b
        .add_variable_path::<i32>("sub/vals", &[x])
        .expect("sub/vals var");
    b.write_variable(v_nested, &[10_i32, 20, 30, 40, 50, 60])
        .expect("write sub/vals");

    let (_, bytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .expect("encode nc4 fixture");
    bytes
}

#[test]
fn classic_formats_schema_data_and_conversions() {
    for (tag, fmt, expected_fmt, expected_mode) in [
        (
            "cdf1",
            NcWriteFormat::Classic,
            NC_FORMAT_CLASSIC,
            NC_NOWRITE,
        ),
        (
            "cdf2",
            NcWriteFormat::Offset64,
            NC_FORMAT_64BIT_OFFSET,
            NC_64BIT_OFFSET,
        ),
        (
            "cdf5",
            NcWriteFormat::Cdf5,
            NC_FORMAT_64BIT_DATA,
            NC_64BIT_DATA,
        ),
    ] {
        let fixture = TempFixture::write(tag, &build_classic_fixture(fmt));
        let ncid = open_ro(&fixture.path);

        let mut got_fmt = -1;
        let mut got_fx = -1;
        let mut got_mode = -1;
        let mut ndims = -1;
        let mut nvars = -1;
        let mut natts = -1;
        let mut unlim = -2;
        // SAFETY: all output pointers point to initialized local stack variables.
        unsafe {
            assert_eq!(nc_inq_format(ncid, &mut got_fmt), NC_NOERR);
            assert_eq!(
                nc_inq_format_extended(ncid, &mut got_fx, &mut got_mode),
                NC_NOERR
            );
            assert_eq!(
                nc_inq(ncid, &mut ndims, &mut nvars, &mut natts, &mut unlim),
                NC_NOERR
            );
        }
        assert_eq!(got_fmt, expected_fmt);
        assert_eq!(got_fx, NC_FORMATX_NC3);
        assert_eq!(got_mode, expected_mode);
        assert_eq!(ndims, 2);
        assert_eq!(natts, 2);
        assert_eq!(unlim, 0);
        assert!(nvars >= 5);

        let mut varid = -1;
        let mut dimid = -1;
        let mut dimlen = 0usize;
        let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
        let mut vtype = -1;
        let mut vndims = -1;
        let mut vdimids = [-1 as c_int; 2];
        let mut vnatts = -1;
        let temp_name = c"temp";
        let x_name = c"x";
        // SAFETY: pointers are valid stack buffers sized per `<netcdf.h>`.
        unsafe {
            assert_eq!(nc_inq_dimid(ncid, x_name.as_ptr(), &mut dimid), NC_NOERR);
            assert_eq!(
                nc_inq_dim(ncid, dimid, name_buf.as_mut_ptr(), &mut dimlen),
                NC_NOERR
            );
            assert_eq!(read_name_buf(&name_buf), "x");
            assert_eq!(dimlen, 4);

            assert_eq!(nc_inq_varid(ncid, temp_name.as_ptr(), &mut varid), NC_NOERR);
            assert_eq!(
                nc_inq_var(
                    ncid,
                    varid,
                    name_buf.as_mut_ptr(),
                    &mut vtype,
                    &mut vndims,
                    vdimids.as_mut_ptr(),
                    &mut vnatts,
                ),
                NC_NOERR
            );
        }
        assert_eq!(read_name_buf(&name_buf), "temp");
        assert_eq!(vtype, NC_DOUBLE);
        assert_eq!(vndims, 2);
        assert_eq!(vdimids, [0, 1]);
        assert_eq!(vnatts, 2);

        // Strided slice read: rows 0 and 2, cols 1 and 3.
        let start = [0usize, 1usize];
        let count = [2usize, 2usize];
        let stride = [2isize, 2isize];
        let mut out = [0.0_f64; 4];
        // SAFETY: buffer lengths match `start`/`count`/`stride` and rank 2.
        unsafe {
            assert_eq!(
                nc_get_vars_double(
                    ncid,
                    varid,
                    start.as_ptr(),
                    count.as_ptr(),
                    stride.as_ptr(),
                    out.as_mut_ptr(),
                ),
                NC_NOERR
            );
        }
        assert_eq!(out, [20.5, 40.75, 100.5, 120.75]);

        // Zero-count slice is a valid no-op even with NULL output buffer.
        let zero_count = [0usize, 2usize];
        // SAFETY: zero-length selection never dereferences `ip`.
        unsafe {
            assert_eq!(
                nc_get_vara_double(
                    ncid,
                    varid,
                    start.as_ptr(),
                    zero_count.as_ptr(),
                    ptr::null_mut()
                ),
                NC_NOERR
            );
        }

        // Fill value inquiry returns explicit `_FillValue`.
        let mut no_fill = -1;
        let mut fill = 0.0_f64;
        // SAFETY: `fill` is aligned and sized for `f64` (`NC_DOUBLE`).
        unsafe {
            assert_eq!(
                nc_inq_var_fill(
                    ncid,
                    varid,
                    &mut no_fill,
                    (&mut fill as *mut f64).cast::<c_void>()
                ),
                NC_NOERR
            );
        }
        assert_eq!(no_fill, 0);
        assert_eq!(fill, -999.0);

        // Cross-type conversion + `NC_ERANGE` when `counts` (`300`, `4000`) overflows `i8`.
        let mut counts_id = -1;
        let mut counts_i8 = [0_i8; 4];
        let mut counts_f64 = [0.0_f64; 4];
        let counts_name = c"counts";
        // SAFETY: buffers match the 4-element `counts` variable.
        unsafe {
            assert_eq!(
                nc_inq_varid(ncid, counts_name.as_ptr(), &mut counts_id),
                NC_NOERR
            );
            assert_eq!(
                nc_get_var_schar(ncid, counts_id, counts_i8.as_mut_ptr()),
                NC_ERANGE
            );
            assert_eq!(
                nc_get_var_double(ncid, counts_id, counts_f64.as_mut_ptr()),
                NC_NOERR
            );
        }
        assert_eq!(counts_i8, [1, -2, 127, 127]);
        assert_eq!(counts_f64, [1.0, -2.0, 300.0, 4000.0]);

        // Text variable & attribute, plus `NC_ECHAR` mismatch check.
        let mut label_id = -1;
        let mut text_buf = [0 as c_char; 4];
        let mut bad_num = [0_i32; 4];
        let label_name = c"label";
        let title_name = c"title";
        let mut title_buf = [0 as c_char; 12];
        // SAFETY: buffers match exact char variable/attribute lengths.
        unsafe {
            assert_eq!(
                nc_inq_varid(ncid, label_name.as_ptr(), &mut label_id),
                NC_NOERR
            );
            assert_eq!(
                nc_get_var_text(ncid, label_id, text_buf.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!(
                nc_get_var_int(ncid, label_id, bad_num.as_mut_ptr()),
                NC_ECHAR
            );
            assert_eq!(
                nc_get_att_text(ncid, NC_GLOBAL, title_name.as_ptr(), title_buf.as_mut_ptr()),
                NC_NOERR
            );
        }
        let text_u8: Vec<u8> = text_buf.iter().map(|&c| c as u8).collect();
        let title_u8: Vec<u8> = title_buf.iter().map(|&c| c as u8).collect();
        assert_eq!(text_u8, b"ABCD");
        assert_eq!(title_u8, b"classic-demo");

        // Scalar 0-D read with NULL start/count/stride.
        let mut scalar_id = -1;
        let mut scalar_val = 0.0_f32;
        let scalar_name = c"scalar_v";
        // SAFETY: 0-D variable ignores start/count/stride pointers.
        unsafe {
            assert_eq!(
                nc_inq_varid(ncid, scalar_name.as_ptr(), &mut scalar_id),
                NC_NOERR
            );
            assert_eq!(
                nc_get_vars_float(
                    ncid,
                    scalar_id,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut scalar_val
                ),
                NC_NOERR
            );
        }
        assert_eq!(scalar_val, 3.25_f32);

        if matches!(fmt, NcWriteFormat::Cdf5) {
            let mut ub_id = -1;
            let mut us_id = -1;
            let mut ui_id = -1;
            let mut i64_id = -1;
            let mut u64_id = -1;
            let mut ub = [0_u8; 4];
            let mut us = [0_u16; 4];
            let mut ui = [0_u32; 4];
            let mut i64v = [0_i64; 4];
            let mut u64v = [0_u64; 4];
            // SAFETY: buffers match the 4-element CDF-5 extended integer variables.
            unsafe {
                assert_eq!(nc_inq_varid(ncid, c"ub".as_ptr(), &mut ub_id), NC_NOERR);
                assert_eq!(nc_inq_varid(ncid, c"us".as_ptr(), &mut us_id), NC_NOERR);
                assert_eq!(nc_inq_varid(ncid, c"ui".as_ptr(), &mut ui_id), NC_NOERR);
                assert_eq!(nc_inq_varid(ncid, c"i64v".as_ptr(), &mut i64_id), NC_NOERR);
                assert_eq!(nc_inq_varid(ncid, c"u64v".as_ptr(), &mut u64_id), NC_NOERR);
                assert_eq!(nc_get_var_uchar(ncid, ub_id, ub.as_mut_ptr()), NC_NOERR);
                assert_eq!(nc_get_var_ushort(ncid, us_id, us.as_mut_ptr()), NC_NOERR);
                assert_eq!(nc_get_var_uint(ncid, ui_id, ui.as_mut_ptr()), NC_NOERR);
                assert_eq!(
                    nc_get_var_longlong(ncid, i64_id, i64v.as_mut_ptr()),
                    NC_NOERR
                );
                assert_eq!(
                    nc_get_var_ulonglong(ncid, u64_id, u64v.as_mut_ptr()),
                    NC_NOERR
                );
            }
            assert_eq!(ub, [0, 12, 200, 255]);
            assert_eq!(us, [0, 100, 40000, 65000]);
            assert_eq!(ui, [0, 42, 3_000_000_000, 4_000_000_000]);
            assert_eq!(i64v, [-10, 0, 10, 1_000_000_000_000]);
            assert_eq!(u64v, [0, 1, 99, 10_000_000_000_000]);
        }

        assert_eq!(nc_close(ncid), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_EBADID);
    }
}

#[test]
fn netcdf4_groups_storage_filters_strings_and_fill() {
    let fixture = TempFixture::write("nc4", &build_nc4_fixture());
    let ncid = open_ro(&fixture.path);

    let mut fmt = -1;
    let mut fx = -1;
    let mut mode = -1;
    // SAFETY: stack output pointers are valid.
    unsafe {
        assert_eq!(nc_inq_format(ncid, &mut fmt), NC_NOERR);
        assert_eq!(nc_inq_format_extended(ncid, &mut fx, &mut mode), NC_NOERR);
    }
    assert_eq!(fmt, NC_FORMAT_NETCDF4);
    assert_eq!(fx, NC_FORMATX_NC_HDF5);
    assert_eq!(mode, NC_NETCDF4);

    // Chunking, deflate, shuffle, and no_fill on `field`.
    let mut field_id = -1;
    let mut storage = -1;
    let mut chunks = [0usize; 2];
    let mut shuffle = -1;
    let mut deflate = -1;
    let mut level = -1;
    let mut no_fill = -1;
    // SAFETY: output pointers and `chunks` slice match rank 2.
    unsafe {
        assert_eq!(
            nc_inq_varid(ncid, c"field".as_ptr(), &mut field_id),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_var_chunking(ncid, field_id, &mut storage, chunks.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_var_deflate(ncid, field_id, &mut shuffle, &mut deflate, &mut level),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_var_fill(ncid, field_id, &mut no_fill, ptr::null_mut()),
            NC_NOERR
        );
    }
    assert_eq!(storage, NC_CHUNKED);
    assert_eq!(chunks, [2, 3]);
    assert_eq!(shuffle, 1);
    assert_eq!(deflate, 1);
    assert_eq!(level, 4);
    assert_eq!(no_fill, 1);

    // String variable & attribute read + `nc_free_string`.
    let mut names_id = -1;
    let mut var_strs = [ptr::null_mut::<c_char>(); 3];
    let mut att_strs = [ptr::null_mut::<c_char>(); 2];
    // SAFETY: pointer arrays match exact lengths of `names` (3) and `tags` (2).
    unsafe {
        assert_eq!(
            nc_inq_varid(ncid, c"names".as_ptr(), &mut names_id),
            NC_NOERR
        );
        assert_eq!(
            nc_get_var_string(ncid, names_id, var_strs.as_mut_ptr()),
            NC_NOERR
        );
        let got_var: Vec<String> = var_strs
            .iter()
            .map(|&p| CStr::from_ptr(p).to_str().expect("utf8").to_owned())
            .collect();
        assert_eq!(got_var, vec!["one", "two", "three"]);
        assert_eq!(
            nc_free_string(var_strs.len(), var_strs.as_mut_ptr()),
            NC_NOERR
        );
        assert!(var_strs.iter().all(|p| p.is_null()));

        assert_eq!(
            nc_get_att_string(ncid, NC_GLOBAL, c"tags".as_ptr(), att_strs.as_mut_ptr()),
            NC_NOERR
        );
        let got_att: Vec<String> = att_strs
            .iter()
            .map(|&p| CStr::from_ptr(p).to_str().expect("utf8").to_owned())
            .collect();
        assert_eq!(got_att, vec!["alpha", "beta"]);
        assert_eq!(
            nc_free_string(att_strs.len(), att_strs.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_free_string(0, ptr::null_mut()), NC_NOERR);
    }

    // Group inquiry and ancestor dimension lookup inside `sub`.
    let mut ngrps = -1;
    let mut grp_ids = [0 as c_int; 1];
    let mut sub_ncid = -1;
    let mut sub_varid = -1;
    let mut sub_dimid = -1;
    let mut vals = [0_i32; 6];
    // SAFETY: stack buffers hold exact counts for the single subgroup `sub`.
    unsafe {
        assert_eq!(
            nc_inq_grps(ncid, &mut ngrps, grp_ids.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(ngrps, 1);
        assert_eq!(
            nc_inq_grp_ncid(ncid, c"sub".as_ptr(), &mut sub_ncid),
            NC_NOERR
        );
        assert_eq!(sub_ncid, grp_ids[0]);
        assert_eq!(
            nc_inq_varid(sub_ncid, c"vals".as_ptr(), &mut sub_varid),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_vardimid(sub_ncid, sub_varid, &mut sub_dimid),
            NC_NOERR
        );
        assert_eq!(
            nc_get_var_int(sub_ncid, sub_varid, vals.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(vals, [10, 20, 30, 40, 50, 60]);
        assert_eq!(nc_close(sub_ncid), NC_EBADID);
    }
    assert_eq!(nc_close(ncid), NC_NOERR);
    // Closing root invalidates child group IDs.
    let mut dummy = 0;
    // SAFETY: `dummy` is valid stack storage.
    unsafe {
        assert_eq!(nc_inq_nvars(sub_ncid, &mut dummy), NC_EBADID);
    }
}

#[test]
fn pointer_guards_and_concurrent_reads() {
    let fixture = TempFixture::write("concurrent", &build_classic_fixture(NcWriteFormat::Classic));
    let cpath = fixture.c_path();
    let mut out_id = 0;
    // SAFETY: intentionally passing NULL / write-mode arguments to verify error codes.
    unsafe {
        assert_eq!(nc_open(ptr::null(), NC_NOWRITE, &mut out_id), NC_EINVAL);
        assert_eq!(
            nc_open(cpath.as_ptr(), NC_NOWRITE, ptr::null_mut()),
            NC_EINVAL
        );
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut out_id), NC_EPERM);
        assert_eq!(nc_inq_format(NC_GLOBAL, &mut out_id), NC_EBADID);
        assert!(!nc_strerror(NC_NOERR).is_null());
        assert!(!nc_inq_libvers().is_null());
    }

    let ncid = open_ro(&fixture.path);
    let mut varid = -1;
    // SAFETY: valid C string and stack output slot.
    unsafe {
        assert_eq!(nc_inq_varid(ncid, c"temp".as_ptr(), &mut varid), NC_NOERR);
        let start = [0usize, 0usize];
        let count = [2usize, 5usize];
        let stride = [1isize, 0isize];
        let mut buf = [0.0_f64; 10];
        assert_eq!(
            nc_get_vara_double(
                ncid,
                varid,
                start.as_ptr(),
                count.as_ptr(),
                buf.as_mut_ptr()
            ),
            NC_EEDGE
        );
        assert_eq!(
            nc_get_vars_double(
                ncid,
                varid,
                start.as_ptr(),
                [2usize, 2usize].as_ptr(),
                stride.as_ptr(),
                buf.as_mut_ptr(),
            ),
            NC_ESTRIDE
        );
        assert_eq!(nc_get_var_double(ncid, varid, ptr::null_mut()), NC_EINVAL);
    }

    let handles: Vec<_> = (0..8)
        .map(|_| {
            thread::spawn(move || {
                for _ in 0..16 {
                    let mut buf = [0.0_f64; 12];
                    // SAFETY: concurrent reads share an immutable `Arc<OpenFile>` handle.
                    let st = unsafe { nc_get_var_double(ncid, varid, buf.as_mut_ptr()) };
                    assert_eq!(st, NC_NOERR);
                    assert_eq!(buf[0], 10.0);
                    assert_eq!(buf[11], 120.75);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("reader thread");
    }
    assert_eq!(nc_close(ncid), NC_NOERR);
}

#[test]
fn emit_optional_c_harness_fixtures() {
    let Ok(dir) = std::env::var("NETCDF_C_ABI_EMIT_DIR") else {
        return;
    };
    let base = PathBuf::from(dir);
    std::fs::create_dir_all(&base).expect("create emit dir");
    std::fs::write(
        base.join("classic.nc"),
        build_classic_fixture(NcWriteFormat::Classic),
    )
    .expect("emit classic.nc");
    std::fs::write(base.join("nc4.nc"), build_nc4_fixture()).expect("emit nc4.nc");
}

#[test]
fn numeric_conversion_edge_bounds() {
    // Build a CDF-5 fixture containing floats/doubles near integer limits and non-finite values.
    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 5).expect("x dim");
    let vf = b.add_variable::<f64>("vals", &[x]).expect("vals var");
    b.write_variable(
        vf,
        &[
            f64::NAN,
            f64::INFINITY,
            9_223_372_036_854_775_808.0_f64, // 2^63: overflows i64
            1.0e39_f64,                      // overflows f32
            42.0_f64,
        ],
    )
    .expect("write vals");
    let (_, bytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Cdf5,
        })
        .expect("encode cdf5");
    let fixture = TempFixture::write("conv_edges", &bytes);
    let ncid = open_ro(&fixture.path);
    let mut varid = -1;
    let mut i64_out = [0_i64; 5];
    let mut f32_out = [0.0_f32; 5];
    let mut u8_out = [0_u8; 5];
    // SAFETY: stack buffers match the 5-element `vals` variable.
    unsafe {
        assert_eq!(nc_inq_varid(ncid, c"vals".as_ptr(), &mut varid), NC_NOERR);
        assert_eq!(
            nc_get_var_longlong(ncid, varid, i64_out.as_mut_ptr()),
            NC_ERANGE
        );
        assert_eq!(
            nc_get_var_float(ncid, varid, f32_out.as_mut_ptr()),
            NC_ERANGE
        );
        assert_eq!(
            nc_get_var_uchar(ncid, varid, u8_out.as_mut_ptr()),
            NC_ERANGE
        );
    }
    assert_eq!(i64_out[0], 0);
    assert_eq!(i64_out[1], i64::MAX);
    assert_eq!(i64_out[2], i64::MAX);
    assert_eq!(i64_out[4], 42);
    assert!(f32_out[0].is_nan());
    assert_eq!(f32_out[1], f32::INFINITY);
    assert_eq!(f32_out[3], f32::MAX);
    assert_eq!(f32_out[4], 42.0);
    assert_eq!(u8_out[4], 42);
    assert_eq!(nc_close(ncid), NC_NOERR);
}
