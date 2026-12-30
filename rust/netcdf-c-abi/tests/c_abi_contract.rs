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
    b.set_variable_chunking(v_chunk, [2, 3])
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
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut out_id), NC_NOERR);
        assert_eq!(nc_close(out_id), NC_NOERR);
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

fn fresh_output_path(tag: &str) -> TempFixture {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!("netcdf_c_abi_out_{tag}_{}_{seq}.nc", std::process::id());
    TempFixture {
        path: std::env::temp_dir().join(name),
    }
}

#[test]
fn write_roundtrip_classic_formats_and_inquiry_on_write_handle() {
    for (tag, cmode, expected_fmt, expected_fx_mode) in [
        ("cdf1", NC_CLOBBER, NC_FORMAT_CLASSIC, NC_WRITE),
        (
            "cdf2",
            NC_CLOBBER | NC_64BIT_OFFSET,
            NC_FORMAT_64BIT_OFFSET,
            NC_64BIT_OFFSET | NC_WRITE,
        ),
        (
            "cdf5",
            NC_CLOBBER | NC_64BIT_DATA,
            NC_FORMAT_64BIT_DATA,
            NC_64BIT_DATA | NC_WRITE,
        ),
    ] {
        let out = fresh_output_path(tag);
        let cpath = out.c_path();
        let mut ncid = -1;
        let mut tdim = -1;
        let mut xdim = -1;
        let mut tvar = -1;
        let mut ivar = -1;
        let mut bvar = -1;
        let mut cvar = -1;
        let mut svar = -1;
        let mut ubvar = -1;
        let mut usvar = -1;
        let mut uivar = -1;
        let mut i64var = -1;
        let mut u64var = -1;
        let mut fill_f64 = -999.0_f64;
        let mut fill_ch = b'?';
        let mut got_fmt = -1;
        let mut got_fx = -1;
        let mut got_mode = -1;

        // SAFETY: all pointers reference initialized local variables sized per `<netcdf.h>`.
        unsafe {
            assert_eq!(nc_create(cpath.as_ptr(), cmode, &mut ncid), NC_NOERR);
            assert_eq!(nc_inq_format(ncid, &mut got_fmt), NC_NOERR);
            assert_eq!(
                nc_inq_format_extended(ncid, &mut got_fx, &mut got_mode),
                NC_NOERR
            );
            assert_eq!(got_fmt, expected_fmt);
            assert_eq!(got_fx, NC_FORMATX_NC3);
            assert_eq!(got_mode, expected_fx_mode);

            assert_eq!(nc_def_dim(ncid, c"time".as_ptr(), 0, &mut tdim), NC_NOERR);
            assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 4, &mut xdim), NC_NOERR);
            let dims2 = [tdim, xdim];
            assert_eq!(
                nc_def_var(
                    ncid,
                    c"temp".as_ptr(),
                    NC_DOUBLE,
                    2,
                    dims2.as_ptr(),
                    &mut tvar
                ),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var(ncid, c"cnt".as_ptr(), NC_INT, 1, &xdim, &mut ivar),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var(ncid, c"flags".as_ptr(), NC_BYTE, 1, &xdim, &mut bvar),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var(ncid, c"label".as_ptr(), NC_CHAR, 1, &xdim, &mut cvar),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var(
                    ncid,
                    c"scalar".as_ptr(),
                    NC_FLOAT,
                    0,
                    ptr::null(),
                    &mut svar
                ),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var_fill(
                    ncid,
                    tvar,
                    NC_FILL,
                    (&mut fill_f64 as *mut f64).cast::<c_void>()
                ),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var_fill(
                    ncid,
                    cvar,
                    NC_FILL,
                    (&mut fill_ch as *mut u8).cast::<c_void>()
                ),
                NC_NOERR
            );
            // Overwriting attributes before first flush is supported.
            assert_eq!(
                nc_put_att_text(ncid, NC_GLOBAL, c"title".as_ptr(), 3, c"old".as_ptr()),
                NC_NOERR
            );
            assert_eq!(
                nc_put_att_text(ncid, NC_GLOBAL, c"title".as_ptr(), 3, c"new".as_ptr()),
                NC_NOERR
            );
            let scale_src = [1.5_f64, -2.5_f64];
            assert_eq!(
                nc_put_att_double(
                    ncid,
                    tvar,
                    c"scale".as_ptr(),
                    NC_FLOAT,
                    2,
                    scale_src.as_ptr()
                ),
                NC_NOERR
            );
            assert_eq!(
                nc_put_att_int(ncid, NC_GLOBAL, c"empty".as_ptr(), NC_INT, 0, ptr::null()),
                NC_NOERR
            );
            if (cmode & NC_64BIT_DATA) != 0 {
                assert_eq!(
                    nc_def_var(ncid, c"ub".as_ptr(), NC_UBYTE, 1, &xdim, &mut ubvar),
                    NC_NOERR
                );
                assert_eq!(
                    nc_def_var(ncid, c"us".as_ptr(), NC_USHORT, 1, &xdim, &mut usvar),
                    NC_NOERR
                );
                assert_eq!(
                    nc_def_var(ncid, c"ui".as_ptr(), NC_UINT, 1, &xdim, &mut uivar),
                    NC_NOERR
                );
                assert_eq!(
                    nc_def_var(ncid, c"i64v".as_ptr(), NC_INT64, 1, &xdim, &mut i64var),
                    NC_NOERR
                );
                assert_eq!(
                    nc_def_var(ncid, c"u64v".as_ptr(), NC_UINT64, 1, &xdim, &mut u64var),
                    NC_NOERR
                );
            }

            // Live inquiry on write handle.
            let mut ndims = -1;
            let mut nvars = -1;
            let mut natts = -1;
            let mut unlim = -2;
            let mut found_id = -1;
            let mut no_fill = -1;
            let mut got_fill = 0.0_f64;
            let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
            let mut qtype = -1;
            let mut qndims = -1;
            let mut qdimids = [-1 as c_int; 2];
            let mut qnatts = -1;
            assert_eq!(
                nc_inq(ncid, &mut ndims, &mut nvars, &mut natts, &mut unlim),
                NC_NOERR
            );
            assert_eq!((ndims, natts, unlim), (2, 2, 0));
            assert!(nvars >= 5);
            assert_eq!(
                nc_inq_varid(ncid, c"temp".as_ptr(), &mut found_id),
                NC_NOERR
            );
            assert_eq!(found_id, tvar);
            assert_eq!(
                nc_inq_var(
                    ncid,
                    tvar,
                    name_buf.as_mut_ptr(),
                    &mut qtype,
                    &mut qndims,
                    qdimids.as_mut_ptr(),
                    &mut qnatts
                ),
                NC_NOERR
            );
            assert_eq!(read_name_buf(&name_buf), "temp");
            assert_eq!((qtype, qndims, qdimids, qnatts), (NC_DOUBLE, 2, [0, 1], 2));
            assert_eq!(
                nc_inq_var_fill(
                    ncid,
                    tvar,
                    &mut no_fill,
                    (&mut got_fill as *mut f64).cast::<c_void>()
                ),
                NC_NOERR
            );
            assert_eq!((no_fill, got_fill), (0, -999.0));

            assert_eq!(nc_enddef(ncid), NC_NOERR);

            // Growing unlimited dim with vara, var1, and strided vars.
            let start0 = [0usize, 0usize];
            let count0 = [2usize, 4usize];
            let rows = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            assert_eq!(
                nc_put_vara_double(ncid, tvar, start0.as_ptr(), count0.as_ptr(), rows.as_ptr()),
                NC_NOERR
            );
            let idx21 = [2usize, 1usize];
            let single = 42.5_f64;
            assert_eq!(
                nc_put_var1_double(ncid, tvar, idx21.as_ptr(), &single),
                NC_NOERR
            );
            let sstart = [2usize, 0usize];
            let scount = [1usize, 2usize];
            let sstride = [1isize, 2isize];
            let svals = [9.0_f64, 11.0_f64];
            assert_eq!(
                nc_put_vars_double(
                    ncid,
                    tvar,
                    sstart.as_ptr(),
                    scount.as_ptr(),
                    sstride.as_ptr(),
                    svals.as_ptr()
                ),
                NC_NOERR
            );
            let mut grown = 0usize;
            assert_eq!(nc_inq_dimlen(ncid, tdim, &mut grown), NC_NOERR);
            assert_eq!(grown, 3);

            // Cross-type write with `NC_ERANGE` (`200` overflows `i8`).
            let i_src = [1_i32, -2, 3, 200];
            assert_eq!(nc_put_var_int(ncid, bvar, i_src.as_ptr()), NC_ERANGE);
            let ivals = [10_i32, -20, 30, 40];
            assert_eq!(nc_put_var_int(ncid, ivar, ivals.as_ptr()), NC_NOERR);
            assert_eq!(nc_put_var_text(ncid, cvar, c"ABCD".as_ptr()), NC_NOERR);
            let c1 = b'Z' as c_char;
            let cidx = [2usize];
            assert_eq!(nc_put_var1_text(ncid, cvar, cidx.as_ptr(), &c1), NC_NOERR);
            let sc = 3.5_f32;
            assert_eq!(nc_put_var_float(ncid, svar, &sc), NC_NOERR);

            if (cmode & NC_64BIT_DATA) != 0 {
                assert_eq!(
                    nc_put_var_uchar(ncid, ubvar, [0_u8, 5, 128, 255].as_ptr()),
                    NC_NOERR
                );
                assert_eq!(
                    nc_put_var_ushort(ncid, usvar, [0_u16, 10, 40000, 65000].as_ptr()),
                    NC_NOERR
                );
                assert_eq!(
                    nc_put_var_uint(
                        ncid,
                        uivar,
                        [0_u32, 7, 3_000_000_000, 4_000_000_000].as_ptr()
                    ),
                    NC_NOERR
                );
                assert_eq!(
                    nc_put_var_longlong(ncid, i64var, [-10_i64, 0, 10, 1_000_000_000_000].as_ptr()),
                    NC_NOERR
                );
                assert_eq!(
                    nc_put_var_ulonglong(ncid, u64var, [0_u64, 1, 99, 10_000_000_000_000].as_ptr()),
                    NC_NOERR
                );
            }

            // Sync, re-enter define mode, add a new attribute, enddef, close.
            assert_eq!(nc_sync(ncid), NC_NOERR);
            assert_eq!(nc_redef(ncid), NC_NOERR);
            assert_eq!(
                nc_put_att_text(ncid, NC_GLOBAL, c"history".as_ptr(), 4, c"done".as_ptr()),
                NC_NOERR
            );
            assert_eq!(nc_enddef(ncid), NC_NOERR);
            assert_eq!(nc_close(ncid), NC_NOERR);
        }

        // Re-open read-only and verify full round-trip fidelity.
        let rncid = open_ro(&out.path);
        let mut rfmt = -1;
        let mut rtvar = -1;
        let mut rbvar = -1;
        let mut rcvar = -1;
        let mut rsvar = -1;
        let mut rtemp = [0.0_f64; 12];
        let mut rflags = [0_i8; 4];
        let mut rlabel = [0 as c_char; 4];
        let mut rscalar = 0.0_f32;
        let mut rtitle = [0 as c_char; 3];
        let mut rhist = [0 as c_char; 4];
        // SAFETY: buffers match written sizes.
        unsafe {
            assert_eq!(nc_inq_format(rncid, &mut rfmt), NC_NOERR);
            assert_eq!(rfmt, expected_fmt);
            assert_eq!(nc_inq_varid(rncid, c"temp".as_ptr(), &mut rtvar), NC_NOERR);
            assert_eq!(nc_inq_varid(rncid, c"flags".as_ptr(), &mut rbvar), NC_NOERR);
            assert_eq!(nc_inq_varid(rncid, c"label".as_ptr(), &mut rcvar), NC_NOERR);
            assert_eq!(
                nc_inq_varid(rncid, c"scalar".as_ptr(), &mut rsvar),
                NC_NOERR
            );
            assert_eq!(
                nc_get_var_double(rncid, rtvar, rtemp.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!(
                nc_get_var_schar(rncid, rbvar, rflags.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!(nc_get_var_text(rncid, rcvar, rlabel.as_mut_ptr()), NC_NOERR);
            assert_eq!(nc_get_var_float(rncid, rsvar, &mut rscalar), NC_NOERR);
            assert_eq!(
                nc_get_att_text(rncid, NC_GLOBAL, c"title".as_ptr(), rtitle.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!(
                nc_get_att_text(rncid, NC_GLOBAL, c"history".as_ptr(), rhist.as_mut_ptr()),
                NC_NOERR
            );
            if (cmode & NC_64BIT_DATA) != 0 {
                let mut rid = -1;
                let mut ru64 = [0_u64; 4];
                assert_eq!(nc_inq_varid(rncid, c"u64v".as_ptr(), &mut rid), NC_NOERR);
                assert_eq!(
                    nc_get_var_ulonglong(rncid, rid, ru64.as_mut_ptr()),
                    NC_NOERR
                );
                assert_eq!(ru64, [0, 1, 99, 10_000_000_000_000]);
            }
        }
        assert_eq!(
            rtemp,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 42.5, 11.0, -999.0]
        );
        assert_eq!(rflags, [1, -2, 3, 127]);
        let rlabel_u8: Vec<u8> = rlabel.iter().map(|&c| c as u8).collect();
        assert_eq!(rlabel_u8, b"ABZD");
        assert_eq!(rscalar, 3.5);
        assert_eq!(rtitle.iter().map(|&c| c as u8).collect::<Vec<_>>(), b"new");
        assert_eq!(rhist.iter().map(|&c| c as u8).collect::<Vec<_>>(), b"done");
        assert_eq!(nc_close(rncid), NC_NOERR);
    }
}

#[test]
fn write_roundtrip_netcdf4_groups_chunking_deflate_fill_and_strings() {
    let out = fresh_output_path("nc4");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut grp = -1;
    let mut xdim = -1;
    let mut sdim = -1;
    let mut zdim = -1;
    let mut fvar = -1;
    let mut svar = -1;
    let mut gvar = -1;
    let mut cvar = -1;

    // SAFETY: all pointers reference live stack buffers matching `<netcdf.h>`.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 6, &mut xdim), NC_NOERR);
        assert_eq!(nc_def_dim(ncid, c"s".as_ptr(), 3, &mut sdim), NC_NOERR);
        assert_eq!(nc_def_grp(ncid, c"sub".as_ptr(), &mut grp), NC_NOERR);
        assert_eq!(nc_def_dim(grp, c"z".as_ptr(), 2, &mut zdim), NC_NOERR);

        assert_eq!(
            nc_def_var(ncid, c"field".as_ptr(), NC_FLOAT, 1, &xdim, &mut fvar),
            NC_NOERR
        );
        let chunk = [3usize];
        assert_eq!(
            nc_def_var_chunking(ncid, fvar, NC_CHUNKED, chunk.as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_def_var_deflate(ncid, fvar, 1, 1, 4), NC_NOERR);
        assert_eq!(
            nc_def_var_fill(ncid, fvar, NC_NOFILL, ptr::null()),
            NC_NOERR
        );

        assert_eq!(
            nc_def_var(ncid, c"contig".as_ptr(), NC_INT, 1, &xdim, &mut cvar),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var_chunking(ncid, cvar, NC_CONTIGUOUS, ptr::null()),
            NC_NOERR
        );

        assert_eq!(
            nc_def_var(ncid, c"names".as_ptr(), NC_STRING, 1, &sdim, &mut svar),
            NC_NOERR
        );
        let sfill = c"MISSING".as_ptr();
        assert_eq!(
            nc_def_var_fill(
                ncid,
                svar,
                NC_FILL,
                (&sfill as *const *const c_char).cast::<c_void>()
            ),
            NC_NOERR
        );

        let tags = [c"alpha".as_ptr(), c"beta".as_ptr()];
        assert_eq!(
            nc_put_att_string(ncid, NC_GLOBAL, c"tags".as_ptr(), 2, tags.as_ptr()),
            NC_NOERR
        );
        let gdims = [zdim, xdim];
        assert_eq!(
            nc_def_var(grp, c"vals".as_ptr(), NC_INT, 2, gdims.as_ptr(), &mut gvar),
            NC_NOERR
        );
        assert_eq!(
            nc_put_att_text(grp, gvar, c"units".as_ptr(), 1, c"m".as_ptr()),
            NC_NOERR
        );

        // Live chunking/deflate/group inquiry on write handle.
        let mut st = -1;
        let mut qchunk = [0usize; 1];
        let mut qshuf = -1;
        let mut qdef = -1;
        let mut qlev = -1;
        let mut qgrp = -1;
        assert_eq!(
            nc_inq_var_chunking(ncid, fvar, &mut st, qchunk.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, qchunk), (NC_CHUNKED, [3]));
        assert_eq!(
            nc_inq_var_deflate(ncid, fvar, &mut qshuf, &mut qdef, &mut qlev),
            NC_NOERR
        );
        assert_eq!((qshuf, qdef, qlev), (1, 1, 4));
        assert_eq!(nc_inq_grp_ncid(ncid, c"sub".as_ptr(), &mut qgrp), NC_NOERR);
        assert_eq!(qgrp, grp);

        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_var_float(ncid, fvar, [0.0_f32, 1.5, 3.0, 4.5, 6.0, 7.5].as_ptr()),
            NC_NOERR
        );
        assert_eq!(
            nc_put_var_int(ncid, cvar, [1_i32, 2, 3, 4, 5, 6].as_ptr()),
            NC_NOERR
        );
        let init_strs = [c"one".as_ptr(), c"two".as_ptr(), c"three".as_ptr()];
        assert_eq!(nc_put_var_string(ncid, svar, init_strs.as_ptr()), NC_NOERR);
        let one_str = c"TWO".as_ptr();
        let sidx = [1usize];
        assert_eq!(
            nc_put_var1_string(ncid, svar, sidx.as_ptr(), &one_str),
            NC_NOERR
        );
        let sl_start = [2usize];
        let sl_count = [1usize];
        let sl_str = [c"THREE".as_ptr()];
        assert_eq!(
            nc_put_vara_string(
                ncid,
                svar,
                sl_start.as_ptr(),
                sl_count.as_ptr(),
                sl_str.as_ptr()
            ),
            NC_NOERR
        );
        let gdata: Vec<i32> = (0..12).collect();
        assert_eq!(nc_put_var_int(grp, gvar, gdata.as_ptr()), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    // Re-open read-only and verify.
    let rncid = open_ro(&out.path);
    let mut rfmt = -1;
    let mut rfvar = -1;
    let mut rsvar = -1;
    let mut rgrp = -1;
    let mut rgvar = -1;
    let mut storage = -1;
    let mut chunks = [0usize; 1];
    let mut shuf = -1;
    let mut def = -1;
    let mut lev = -1;
    let mut no_fill = -1;
    let mut fdata = [0.0_f32; 6];
    let mut sptrs = [ptr::null_mut::<c_char>(); 3];
    let mut tptrs = [ptr::null_mut::<c_char>(); 2];
    let mut gvals = [0_i32; 12];
    // SAFETY: buffers match written variable and attribute lengths.
    unsafe {
        assert_eq!(nc_inq_format(rncid, &mut rfmt), NC_NOERR);
        assert_eq!(rfmt, NC_FORMAT_NETCDF4);
        assert_eq!(nc_inq_varid(rncid, c"field".as_ptr(), &mut rfvar), NC_NOERR);
        assert_eq!(
            nc_inq_var_chunking(rncid, rfvar, &mut storage, chunks.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_var_deflate(rncid, rfvar, &mut shuf, &mut def, &mut lev),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_var_fill(rncid, rfvar, &mut no_fill, ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(nc_get_var_float(rncid, rfvar, fdata.as_mut_ptr()), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"names".as_ptr(), &mut rsvar), NC_NOERR);
        assert_eq!(
            nc_get_var_string(rncid, rsvar, sptrs.as_mut_ptr()),
            NC_NOERR
        );
        let got_strs: Vec<String> = sptrs
            .iter()
            .map(|&p| CStr::from_ptr(p).to_str().expect("utf8").to_owned())
            .collect();
        assert_eq!(got_strs, vec!["one", "TWO", "THREE"]);
        assert_eq!(nc_free_string(3, sptrs.as_mut_ptr()), NC_NOERR);
        assert_eq!(
            nc_get_att_string(rncid, NC_GLOBAL, c"tags".as_ptr(), tptrs.as_mut_ptr()),
            NC_NOERR
        );
        let got_tags: Vec<String> = tptrs
            .iter()
            .map(|&p| CStr::from_ptr(p).to_str().expect("utf8").to_owned())
            .collect();
        assert_eq!(got_tags, vec!["alpha", "beta"]);
        assert_eq!(nc_free_string(2, tptrs.as_mut_ptr()), NC_NOERR);
        assert_eq!(nc_inq_grp_ncid(rncid, c"sub".as_ptr(), &mut rgrp), NC_NOERR);
        assert_eq!(nc_inq_varid(rgrp, c"vals".as_ptr(), &mut rgvar), NC_NOERR);
        assert_eq!(nc_get_var_int(rgrp, rgvar, gvals.as_mut_ptr()), NC_NOERR);
    }
    assert_eq!(
        (storage, chunks, shuf, def, lev, no_fill),
        (NC_CHUNKED, [3], 1, 1, 4, 1)
    );
    assert_eq!(fdata, [0.0, 1.5, 3.0, 4.5, 6.0, 7.5]);
    assert_eq!(gvals, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(nc_close(rncid), NC_NOERR);
}

#[test]
fn write_nc4_classic_model_and_empty_files() {
    for (tag, cmode, expected_fmt) in [
        ("empty_c", NC_CLOBBER, NC_FORMAT_CLASSIC),
        ("empty_n4", NC_CLOBBER | NC_NETCDF4, NC_FORMAT_NETCDF4),
        (
            "n4_classic",
            NC_CLOBBER | NC_NETCDF4 | NC_CLASSIC_MODEL,
            NC_FORMAT_NETCDF4_CLASSIC,
        ),
    ] {
        let out = fresh_output_path(tag);
        let mut ncid = -1;
        // SAFETY: valid path and stack pointer.
        unsafe {
            assert_eq!(nc_create(out.c_path().as_ptr(), cmode, &mut ncid), NC_NOERR);
            if (cmode & NC_CLASSIC_MODEL) != 0 {
                let mut g = -1;
                assert_eq!(nc_def_grp(ncid, c"nope".as_ptr(), &mut g), NC_ENOTNC4);
                let mut xd = -1;
                let mut v = -1;
                assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 4, &mut xd), NC_NOERR);
                assert_eq!(
                    nc_def_var(ncid, c"v".as_ptr(), NC_INT64, 1, &xd, &mut v),
                    NC_EBADTYPE
                );
                assert_eq!(
                    nc_def_var(ncid, c"v".as_ptr(), NC_STRING, 1, &xd, &mut v),
                    NC_ENOTNC4
                );
            }
            assert_eq!(nc_close(ncid), NC_NOERR);
        }
        let rncid = open_ro(&out.path);
        let mut rfmt = -1;
        let mut ndims = -1;
        // SAFETY: valid stack pointers.
        unsafe {
            assert_eq!(nc_inq_format(rncid, &mut rfmt), NC_NOERR);
            assert_eq!(nc_inq_ndims(rncid, &mut ndims), NC_NOERR);
        }
        assert_eq!(rfmt, expected_fmt);
        assert_eq!(ndims, i32::from((cmode & NC_CLASSIC_MODEL) != 0));
        assert_eq!(nc_close(rncid), NC_NOERR);
    }
}

#[test]
fn write_invalid_args_mode_guards_and_unaligned_fill() {
    let out = fresh_output_path("guards");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dummy = -1;
    let overlong = CString::new("a".repeat(NC_MAX_NAME + 1)).expect("long name");
    let bad_utf8 = [0xFFu8, 0x00u8];

    // SAFETY: intentionally exercising NULL, invalid UTF-8, wrong-mode, and unaligned buffers.
    unsafe {
        assert_eq!(nc_create(ptr::null(), NC_CLOBBER, &mut ncid), NC_EINVAL);
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_CLOBBER, ptr::null_mut()),
            NC_EINVAL
        );
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_64BIT_OFFSET, &mut ncid),
            NC_EINVAL
        );
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_64BIT_DATA | NC_CLASSIC_MODEL, &mut ncid),
            NC_EINVAL
        );
        assert_eq!(nc_create(cpath.as_ptr(), NC_CLOBBER, &mut ncid), NC_NOERR);
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NOCLOBBER, &mut dummy),
            NC_EEXIST
        );

        assert_eq!(nc_redef(ncid), NC_EINDEFINE);
        assert_eq!(nc_sync(ncid), NC_EINDEFINE);
        assert_eq!(nc_def_dim(ncid, ptr::null(), 4, &mut dummy), NC_EINVAL);
        assert_eq!(nc_def_dim(ncid, c"".as_ptr(), 4, &mut dummy), NC_EINVAL);
        assert_eq!(nc_def_dim(ncid, c"a/b".as_ptr(), 4, &mut dummy), NC_EINVAL);
        assert_eq!(
            nc_def_dim(ncid, overlong.as_ptr(), 4, &mut dummy),
            NC_EMAXNAME
        );
        assert_eq!(
            nc_def_dim(ncid, bad_utf8.as_ptr().cast::<c_char>(), 4, &mut dummy),
            NC_EINVAL
        );
        assert_eq!(nc_def_grp(ncid, c"g".as_ptr(), &mut dummy), NC_ENOTNC4);

        let mut tdim = -1;
        let mut xdim = -1;
        let mut varid = -1;
        assert_eq!(nc_def_dim(ncid, c"t".as_ptr(), 0, &mut tdim), NC_NOERR);
        assert_eq!(
            nc_def_dim(ncid, c"t".as_ptr(), 3, &mut dummy),
            NC_ENAMEINUSE
        );
        assert_eq!(nc_def_dim(ncid, c"t2".as_ptr(), 0, &mut dummy), NC_EUNLIMIT);
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 4, &mut xdim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_DOUBLE, 1, ptr::null(), &mut dummy),
            NC_EINVAL
        );
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_STRING, 1, &xdim, &mut dummy),
            NC_ENOTNC4
        );
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_DOUBLE, 1, &xdim, &mut varid),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"v".as_ptr(), NC_DOUBLE, 1, &xdim, &mut dummy),
            NC_ENAMEINUSE
        );
        assert_eq!(
            nc_def_var_chunking(ncid, NC_GLOBAL, NC_CHUNKED, ptr::null()),
            NC_EGLOBAL
        );
        assert_eq!(
            nc_def_var_chunking(ncid, varid, NC_CHUNKED, [2usize].as_ptr()),
            NC_ENOTNC4
        );
        assert_eq!(nc_def_var_deflate(ncid, varid, 1, 1, 4), NC_ENOTNC4);
        assert_eq!(nc_def_var_fill(ncid, varid, 99, ptr::null()), NC_EINVAL);

        // Unaligned f64 pointer passed through `const void*`.
        let mut raw_bytes = [0u8; 16];
        let val_bytes = (-123.5_f64).to_ne_bytes();
        raw_bytes[1..9].copy_from_slice(&val_bytes);
        assert_eq!(
            nc_def_var_fill(
                ncid,
                varid,
                NC_FILL,
                raw_bytes[1..].as_ptr().cast::<c_void>()
            ),
            NC_NOERR
        );

        assert_eq!(
            nc_put_att_text(
                ncid,
                NC_GLOBAL,
                c"bad".as_ptr(),
                2,
                bad_utf8.as_ptr().cast::<c_char>()
            ),
            NC_EINVAL
        );
        assert_eq!(
            nc_put_att_text(ncid, NC_GLOBAL, c"k".as_ptr(), 2, c"v1".as_ptr()),
            NC_NOERR
        );
        assert_eq!(
            nc_put_att_int(ncid, varid, c"_FillValue".as_ptr(), NC_INT, 1, &1_i32),
            NC_EBADTYPE
        );
        assert_eq!(
            nc_put_var_double(ncid, varid, [1.0, 2.0, 3.0, 4.0].as_ptr()),
            NC_EINDEFINE
        );
        assert_eq!(
            nc_get_var_double(ncid, varid, ptr::null_mut()),
            NC_EINDEFINE
        );

        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(nc_enddef(ncid), NC_ENOTINDEFINE);
        assert_eq!(
            nc_def_dim(ncid, c"z".as_ptr(), 2, &mut dummy),
            NC_ENOTINDEFINE
        );
        assert_eq!(
            nc_get_var_double(ncid, varid, ptr::null_mut()),
            NC_ECANTREAD
        );
        assert_eq!(
            nc_put_vara_double(
                ncid,
                varid,
                [0usize].as_ptr(),
                [5usize].as_ptr(),
                [1.0; 5].as_ptr()
            ),
            NC_EEDGE
        );
        assert_eq!(
            nc_put_vars_double(
                ncid,
                varid,
                [0usize].as_ptr(),
                [2usize].as_ptr(),
                [0isize].as_ptr(),
                [1.0; 2].as_ptr()
            ),
            NC_ESTRIDE
        );
        assert_eq!(
            nc_put_var1_double(ncid, varid, [4usize].as_ptr(), &1.0_f64),
            NC_EINVALCOORDS
        );
        assert_eq!(nc_put_var_double(ncid, NC_GLOBAL, &1.0_f64), NC_EGLOBAL);
        assert_eq!(nc_put_var_double(ncid, varid, ptr::null()), NC_EINVAL);
        assert_eq!(
            nc_put_var_double(ncid, varid, [1.0, 2.0, 3.0, 4.0].as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_sync(ncid), NC_NOERR);
        // Updating a regular attribute already flushed by `nc_sync` inside `nc_redef` succeeds.
        assert_eq!(nc_redef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_att_text(ncid, NC_GLOBAL, c"k".as_ptr(), 2, c"v2".as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);
        let mut att_buf = [0 as c_char; 8];
        let verify_ncid = open_ro(&out.path);
        assert_eq!(
            nc_get_att_text(verify_ncid, NC_GLOBAL, c"k".as_ptr(), att_buf.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(&att_buf[..2], &[b'v' as c_char, b'2' as c_char]);
        assert_eq!(nc_close(verify_ncid), NC_NOERR);
    }

    // Read-only handle rejects write/define calls with `NC_EPERM` / `NC_ENOTINDEFINE`.
    let rncid = open_ro(&out.path);
    // SAFETY: stack pointers are valid.
    unsafe {
        assert_eq!(nc_redef(rncid), NC_EPERM);
        assert_eq!(nc_enddef(rncid), NC_ENOTINDEFINE);
        assert_eq!(nc_sync(rncid), NC_NOERR);
        assert_eq!(nc_def_dim(rncid, c"z".as_ptr(), 2, &mut dummy), NC_EPERM);
        assert_eq!(nc_put_var_double(rncid, 0, [1.0; 4].as_ptr()), NC_EPERM);
    }
    assert_eq!(nc_close(rncid), NC_NOERR);

    // Every new error code has a non-empty `nc_strerror` message.
    for code in [
        NC_EEXIST,
        NC_ENOTINDEFINE,
        NC_EINDEFINE,
        NC_ENAMEINUSE,
        NC_EGLOBAL,
        NC_ESTS,
        NC_EUNLIMIT,
        NC_EDIMSIZE,
        NC_ECANTWRITE,
        NC_ECANTCREATE,
    ] {
        // SAFETY: `nc_strerror` always returns a valid static C string pointer.
        let msg = unsafe { CStr::from_ptr(nc_strerror(code)) }
            .to_str()
            .expect("utf8 error");
        assert!(!msg.is_empty());
    }
}

#[test]
fn write_nc4_string_and_filter_guards_and_concurrent_writers() {
    let out = fresh_output_path("nc4_guards");
    let mut ncid = -1;
    let mut xdim = -1;
    let mut fvar = -1;
    let mut svar = -1;
    let mut scvar = -1;
    // SAFETY: intentionally passing invalid filter/string args.
    unsafe {
        assert_eq!(
            nc_create(out.c_path().as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 2, &mut xdim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"f".as_ptr(), NC_FLOAT, 1, &xdim, &mut fvar),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"s".as_ptr(), NC_STRING, 1, &xdim, &mut svar),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"sc".as_ptr(), NC_FLOAT, 0, ptr::null(), &mut scvar),
            NC_NOERR
        );
        assert_eq!(nc_def_var_deflate(ncid, fvar, 0, 1, 10), NC_EINVAL);
        assert_eq!(nc_def_var_deflate(ncid, scvar, 1, 1, 1), NC_EINVAL);
        assert_eq!(
            nc_def_var_chunking(ncid, scvar, NC_CHUNKED, [1usize].as_ptr()),
            NC_EINVAL
        );
        assert_eq!(
            nc_def_var_fill(ncid, svar, NC_NOFILL, ptr::null()),
            NC_EINVAL
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        let null_item = [c"ok".as_ptr(), ptr::null()];
        assert_eq!(nc_put_var_string(ncid, svar, null_item.as_ptr()), NC_EINVAL);
        assert_eq!(nc_put_var_int(ncid, svar, [1, 2].as_ptr()), NC_EBADTYPE);
        assert_eq!(nc_put_var_text(ncid, fvar, c"ab".as_ptr()), NC_ECHAR);
        // Uninitialized non-empty NC_STRING variable rejects flush with NC_EINVAL (handle is invalidated).
        assert_eq!(nc_close(ncid), NC_EINVAL);
        assert_eq!(nc_close(ncid), NC_EBADID);
    }

    // Rejected NULL string write must not poison subsequent valid write and close.
    let out_ok = fresh_output_path("nc4_recover");
    let mut ncid2 = -1;
    let mut xd2 = -1;
    let mut sv2 = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(
                out_ok.c_path().as_ptr(),
                NC_CLOBBER | NC_NETCDF4,
                &mut ncid2
            ),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid2, c"x".as_ptr(), 2, &mut xd2), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid2, c"s".as_ptr(), NC_STRING, 1, &xd2, &mut sv2),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid2), NC_NOERR);
        let null_item = [c"ok".as_ptr(), ptr::null()];
        assert_eq!(nc_put_var_string(ncid2, sv2, null_item.as_ptr()), NC_EINVAL);
        let good_items = [c"a".as_ptr(), c"b".as_ptr()];
        assert_eq!(nc_put_var_string(ncid2, sv2, good_items.as_ptr()), NC_NOERR);
        assert_eq!(nc_close(ncid2), NC_NOERR);
    }

    // Concurrent independent write handles must not deadlock or corrupt data.
    let paths: Vec<TempFixture> = (0..4)
        .map(|i| fresh_output_path(&format!("conc_{i}")))
        .collect();
    let handles: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(idx, fixture)| {
            let cpath = fixture.c_path();
            thread::spawn(move || {
                let mut wid = -1;
                let mut d = -1;
                let mut v = -1;
                let vals = [
                    idx as i32,
                    idx as i32 + 10,
                    idx as i32 + 20,
                    idx as i32 + 30,
                ];
                // SAFETY: each thread owns an independent file handle and stack buffers.
                unsafe {
                    assert_eq!(nc_create(cpath.as_ptr(), NC_CLOBBER, &mut wid), NC_NOERR);
                    assert_eq!(nc_def_dim(wid, c"x".as_ptr(), 4, &mut d), NC_NOERR);
                    assert_eq!(
                        nc_def_var(wid, c"v".as_ptr(), NC_INT, 1, &d, &mut v),
                        NC_NOERR
                    );
                    assert_eq!(nc_enddef(wid), NC_NOERR);
                    assert_eq!(nc_put_var_int(wid, v, vals.as_ptr()), NC_NOERR);
                    assert_eq!(nc_close(wid), NC_NOERR);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("writer thread");
    }
    for (idx, fixture) in paths.iter().enumerate() {
        let rid = open_ro(&fixture.path);
        let mut out_vals = [0_i32; 4];
        // SAFETY: buffer matches the 4-element `v` variable.
        unsafe {
            assert_eq!(nc_get_var_int(rid, 0, out_vals.as_mut_ptr()), NC_NOERR);
        }
        assert_eq!(
            out_vals,
            [
                idx as i32,
                idx as i32 + 10,
                idx as i32 + 20,
                idx as i32 + 30
            ]
        );
        assert_eq!(nc_close(rid), NC_NOERR);
    }
}

#[test]
fn write_def_var_fill_and_char_attr_preserve_state_on_error() {
    let out = fresh_output_path("fill_atomic");
    let mut ncid = -1;
    let mut xdim = -1;
    let mut cvar = -1;
    let mut svar = -1;
    let mut no_fill = -1;
    let mut got_ch = 0u8;
    let bad_ch = 0xFFu8;
    let ok_ch = b'?';
    let alt_ch = b'!';
    let null_str: *const c_char = ptr::null();

    // SAFETY: stack buffers match `<netcdf.h>` pointer contracts.
    unsafe {
        assert_eq!(
            nc_create(out.c_path().as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 2, &mut xdim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"ch".as_ptr(), NC_CHAR, 1, &xdim, &mut cvar),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"st".as_ptr(), NC_STRING, 1, &xdim, &mut svar),
            NC_NOERR
        );

        // Failing `nc_def_var_fill` on `NC_CHAR` with invalid UTF-8 must leave `no_fill` at 0.
        assert_eq!(
            nc_def_var_fill(
                ncid,
                cvar,
                NC_NOFILL,
                (&bad_ch as *const u8).cast::<c_void>()
            ),
            NC_EINVAL
        );
        assert_eq!(
            nc_inq_var_fill(ncid, cvar, &mut no_fill, ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(no_fill, 0);

        // Failing `nc_def_var_fill` on `NC_STRING` with NULL inner pointer must leave `no_fill` at 0.
        assert_eq!(
            nc_def_var_fill(
                ncid,
                svar,
                NC_FILL,
                (&null_str as *const *const c_char).cast::<c_void>()
            ),
            NC_EINVAL
        );
        assert_eq!(
            nc_inq_var_fill(ncid, svar, &mut no_fill, ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(no_fill, 0);

        // Sync an `NC_CHAR` `_FillValue`, then verify rejected updates preserve both `no_fill` and fill byte.
        assert_eq!(
            nc_def_var_fill(ncid, cvar, NC_FILL, (&ok_ch as *const u8).cast::<c_void>()),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        let init_strs = [c"a".as_ptr(), c"b".as_ptr()];
        assert_eq!(nc_put_var_string(ncid, svar, init_strs.as_ptr()), NC_NOERR);
        assert_eq!(nc_sync(ncid), NC_NOERR);
        assert_eq!(nc_redef(ncid), NC_NOERR);

        // Synced `NC_CHAR` `_FillValue` rejects overwrite with `NC_EPERM` without mutating cached fill value.
        assert_eq!(
            nc_put_att_text(
                ncid,
                cvar,
                c"_FillValue".as_ptr(),
                1,
                (&alt_ch as *const u8).cast::<c_char>()
            ),
            NC_EPERM
        );
        assert_eq!(
            nc_inq_var_fill(
                ncid,
                cvar,
                &mut no_fill,
                (&mut got_ch as *mut u8).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!((no_fill, got_ch), (0, b'?'));

        assert_eq!(
            nc_def_var_fill(
                ncid,
                cvar,
                NC_NOFILL,
                (&alt_ch as *const u8).cast::<c_void>()
            ),
            NC_EPERM
        );
        assert_eq!(
            nc_inq_var_fill(
                ncid,
                cvar,
                &mut no_fill,
                (&mut got_ch as *mut u8).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!((no_fill, got_ch), (0, b'?'));
        assert_eq!(nc_close(ncid), NC_NOERR);
    }
}

#[test]
fn c_abi_nc_def_grp_preserves_empty_nested_subgroups() {
    let out = fresh_output_path("empty_groups");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut g1 = -1;
    let mut g2 = -1;

    // SAFETY: valid pointers and NUL-terminated names for C-ABI write/read roundtrip.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_grp(ncid, c"alpha".as_ptr(), &mut g1), NC_NOERR);
        assert_eq!(nc_def_grp(g1, c"empty_leaf".as_ptr(), &mut g2), NC_NOERR);
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);

        let mut ro_ncid = -1;
        let mut ro_g1 = -1;
        let mut ro_g2 = -1;
        assert_eq!(nc_open(cpath.as_ptr(), NC_NOWRITE, &mut ro_ncid), NC_NOERR);
        assert_eq!(
            nc_inq_grp_ncid(ro_ncid, c"alpha".as_ptr(), &mut ro_g1),
            NC_NOERR
        );
        assert_eq!(
            nc_inq_grp_ncid(ro_g1, c"empty_leaf".as_ptr(), &mut ro_g2),
            NC_NOERR
        );
        assert_eq!(nc_close(ro_ncid), NC_NOERR);
    }
}

#[test]
fn nc_open_nc_write_supports_classic_and_nc4_in_place_updates() {
    // 1. Classic in-place read-write open: read existing data, redef+attr, append record, sync, verify.
    let classic_out = fresh_output_path("nc_write_classic");
    std::fs::write(
        &classic_out.path,
        build_classic_fixture(NcWriteFormat::Classic),
    )
    .unwrap();
    let cpath = classic_out.c_path();
    let mut ncid = -1;
    // SAFETY: valid pointers and C strings.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut ncid), NC_NOERR);
        let mut varid = -1;
        assert_eq!(nc_inq_varid(ncid, c"temp".as_ptr(), &mut varid), NC_NOERR);
        let mut initial = [0.0_f64; 12];
        assert_eq!(
            nc_get_var_double(ncid, varid, initial.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(initial[0], 10.0);

        assert_eq!(nc_redef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_att_text(ncid, NC_GLOBAL, c"edited".as_ptr(), 3, c"yes".as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);

        // Append record index 3 along unlimited dimension `time` (3 -> 4 records).
        let start = [3_usize, 0_usize];
        let count = [1_usize, 4_usize];
        let new_rec = [901.0_f64, 902.0, 903.0, 904.0];
        assert_eq!(
            nc_put_vara_double(
                ncid,
                varid,
                start.as_ptr(),
                count.as_ptr(),
                new_rec.as_ptr()
            ),
            NC_NOERR
        );
        assert_eq!(nc_sync(ncid), NC_NOERR);

        let mut got_rec = [0.0_f64; 4];
        assert_eq!(
            nc_get_vara_double(
                ncid,
                varid,
                start.as_ptr(),
                count.as_ptr(),
                got_rec.as_mut_ptr()
            ),
            NC_NOERR
        );
        assert_eq!(got_rec, new_rec);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }
    let ro = open_ro(&classic_out.path);
    let mut tlen = 0usize;
    let mut tdim = -1;
    let mut att_buf = [0 as c_char; 8];
    // SAFETY: valid pointers and C strings.
    unsafe {
        assert_eq!(nc_inq_dimid(ro, c"time".as_ptr(), &mut tdim), NC_NOERR);
        assert_eq!(nc_inq_dimlen(ro, tdim, &mut tlen), NC_NOERR);
        assert_eq!(tlen, 4);
        assert_eq!(
            nc_get_att_text(ro, NC_GLOBAL, c"edited".as_ptr(), att_buf.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!(
            &att_buf[..3],
            &[b'y' as c_char, b'e' as c_char, b's' as c_char]
        );
        assert_eq!(nc_close(ro), NC_NOERR);
    }

    // 2. NetCDF-4 in-place read-write open: add attr, group, dim, var, write data, sync, verify.
    #[cfg(feature = "netcdf4")]
    {
        let nc4_out = fresh_output_path("nc_write_nc4");
        let nc4_cpath = nc4_out.c_path();
        let mut w_id = -1;
        let mut d_x = -1;
        let mut v_base = -1;
        // SAFETY: valid pointers and C strings.
        unsafe {
            assert_eq!(
                nc_create(nc4_cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut w_id),
                NC_NOERR
            );
            assert_eq!(nc_def_dim(w_id, c"x".as_ptr(), 3, &mut d_x), NC_NOERR);
            assert_eq!(
                nc_def_var(w_id, c"base".as_ptr(), NC_INT, 1, &d_x, &mut v_base),
                NC_NOERR
            );
            assert_eq!(nc_enddef(w_id), NC_NOERR);
            assert_eq!(
                nc_put_var_int(w_id, v_base, [10_i32, 20, 30].as_ptr()),
                NC_NOERR
            );
            assert_eq!(nc_close(w_id), NC_NOERR);

            let mut rw_id = -1;
            assert_eq!(nc_open(nc4_cpath.as_ptr(), NC_WRITE, &mut rw_id), NC_NOERR);
            let mut cur_base = [0_i32; 3];
            assert_eq!(nc_get_var_int(rw_id, 0, cur_base.as_mut_ptr()), NC_NOERR);
            assert_eq!(cur_base, [10, 20, 30]);

            assert_eq!(nc_redef(rw_id), NC_NOERR);
            assert_eq!(
                nc_put_att_text(rw_id, NC_GLOBAL, c"status".as_ptr(), 7, c"updated".as_ptr()),
                NC_NOERR
            );
            let mut grp_id = -1;
            assert_eq!(nc_def_grp(rw_id, c"sub".as_ptr(), &mut grp_id), NC_NOERR);
            let mut d_y = -1;
            let mut v_sub = -1;
            assert_eq!(nc_def_dim(grp_id, c"y".as_ptr(), 2, &mut d_y), NC_NOERR);
            assert_eq!(
                nc_def_var(grp_id, c"vals".as_ptr(), NC_DOUBLE, 1, &d_y, &mut v_sub),
                NC_NOERR
            );
            assert_eq!(nc_def_var_deflate(grp_id, v_sub, 1, 1, 4), NC_NOERR);
            assert_eq!(nc_enddef(rw_id), NC_NOERR);
            assert_eq!(
                nc_put_var_double(grp_id, v_sub, [1.5_f64, 2.5].as_ptr()),
                NC_NOERR
            );
            assert_eq!(nc_sync(rw_id), NC_NOERR);
            let mut got_sub = [0.0_f64; 2];
            assert_eq!(
                nc_get_var_double(grp_id, v_sub, got_sub.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!(got_sub, [1.5, 2.5]);
            assert_eq!(nc_close(rw_id), NC_NOERR);
        }
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_long_names_exceeding_legacy_limit_roundtrip_safely() {
    let out = fresh_output_path("long_names_nc4");
    let cpath = out.c_path();
    let long_dim_str = format!("dim_{}", "α".repeat(160)); // > 320 UTF-8 bytes
    let long_var_str = format!("var_{}", "x".repeat(300));
    let long_att_str = format!("att_{}", "y".repeat(290));
    let long_dim = CString::new(long_dim_str.clone()).unwrap();
    let long_var = CString::new(long_var_str.clone()).unwrap();
    let long_att = CString::new(long_att_str.clone()).unwrap();

    let mut ncid = -1;
    let mut dimid = -1;
    let mut varid = -1;
    // SAFETY: valid C strings and output buffers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, long_dim.as_ptr(), 4, &mut dimid), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, long_var.as_ptr(), NC_INT, 1, &dimid, &mut varid),
            NC_NOERR
        );
        assert_eq!(
            nc_put_att_text(ncid, varid, long_att.as_ptr(), 2, c"ok".as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_var_int(ncid, varid, [1_i32, 2, 3, 4].as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    let ro = open_ro(&out.path);
    // SAFETY: exact `NC_MAX_NAME + 1` buffers and dynamically sized full buffers.
    unsafe {
        let mut short_buf = [0 as c_char; NC_MAX_NAME + 1];
        assert_eq!(nc_inq_dimname(ro, 0, short_buf.as_mut_ptr()), NC_NOERR);
        let trunc_dim = CStr::from_ptr(short_buf.as_ptr()).to_str().unwrap();
        assert!(trunc_dim.len() <= NC_MAX_NAME);
        assert!(long_dim_str.starts_with(trunc_dim));

        assert_eq!(nc_inq_varname(ro, 0, short_buf.as_mut_ptr()), NC_NOERR);
        let trunc_var = CStr::from_ptr(short_buf.as_ptr()).to_str().unwrap();
        assert_eq!(trunc_var, &long_var_str[..NC_MAX_NAME]);

        assert_eq!(nc_inq_attname(ro, 0, 0, short_buf.as_mut_ptr()), NC_NOERR);
        let trunc_att = CStr::from_ptr(short_buf.as_ptr()).to_str().unwrap();
        assert_eq!(trunc_att, &long_att_str[..NC_MAX_NAME]);

        let mut full_len = 0usize;
        assert_eq!(
            nc_inq_dimname_full(ro, 0, 0, ptr::null_mut(), &mut full_len),
            NC_NOERR
        );
        assert_eq!(full_len, long_dim_str.len());
        let mut full_buf = vec![0 as c_char; full_len + 1];
        assert_eq!(
            nc_inq_dimname_full(
                ro,
                0,
                full_buf.len(),
                full_buf.as_mut_ptr(),
                ptr::null_mut()
            ),
            NC_NOERR
        );
        assert_eq!(
            CStr::from_ptr(full_buf.as_ptr()).to_str().unwrap(),
            long_dim_str
        );

        assert_eq!(
            nc_inq_varname_full(ro, 0, 0, ptr::null_mut(), &mut full_len),
            NC_NOERR
        );
        assert_eq!(full_len, long_var_str.len());
        let mut var_buf = vec![0 as c_char; full_len + 1];
        assert_eq!(
            nc_inq_varname_full(ro, 0, var_buf.len(), var_buf.as_mut_ptr(), ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(
            CStr::from_ptr(var_buf.as_ptr()).to_str().unwrap(),
            long_var_str
        );

        assert_eq!(
            nc_inq_attname_full(ro, 0, 0, 0, ptr::null_mut(), &mut full_len),
            NC_NOERR
        );
        assert_eq!(full_len, long_att_str.len());
        let mut att_buf = vec![0 as c_char; full_len + 1];
        assert_eq!(
            nc_inq_attname_full(
                ro,
                0,
                0,
                att_buf.len(),
                att_buf.as_mut_ptr(),
                ptr::null_mut()
            ),
            NC_NOERR
        );
        assert_eq!(
            CStr::from_ptr(att_buf.as_ptr()).to_str().unwrap(),
            long_att_str
        );

        assert_eq!(nc_close(ro), NC_NOERR);
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc_open_nc_write_nc4_pending_fill_value_contracts() {
    let out = fresh_output_path("nc4_edit_pending_fill");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut dimid = -1;
    let mut base_id = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 3, &mut dimid), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"base".as_ptr(), NC_INT, 1, &dimid, &mut base_id),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(
            nc_put_var_int(ncid, base_id, [10_i32, 20, 30].as_ptr()),
            NC_NOERR
        );
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    let mut edit_id = -1;
    let mut d_x = -1;
    let mut f32_id = -1;
    let mut s_def_id = -1;
    let mut s_att_id = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut edit_id), NC_NOERR);
        assert_eq!(nc_inq_dimid(edit_id, c"x".as_ptr(), &mut d_x), NC_NOERR);
        assert_eq!(nc_redef(edit_id), NC_NOERR);
        assert_eq!(
            nc_def_var(edit_id, c"f32_v".as_ptr(), NC_FLOAT, 1, &d_x, &mut f32_id),
            NC_NOERR
        );
        let bad_f64 = -999.0_f64;
        assert_eq!(
            nc_put_att_double(
                edit_id,
                f32_id,
                c"_FillValue".as_ptr(),
                NC_DOUBLE,
                1,
                &bad_f64
            ),
            NC_EBADTYPE
        );
        let two_f32 = [1.0_f32, 2.0_f32];
        assert_eq!(
            nc_put_att_float(
                edit_id,
                f32_id,
                c"_FillValue".as_ptr(),
                NC_FLOAT,
                2,
                two_f32.as_ptr()
            ),
            NC_EINVAL
        );
        let good_f32 = -999.5_f32;
        assert_eq!(
            nc_put_att_float(
                edit_id,
                f32_id,
                c"_FillValue".as_ptr(),
                NC_FLOAT,
                1,
                &good_f32
            ),
            NC_NOERR
        );

        assert_eq!(
            nc_def_var(
                edit_id,
                c"s_def".as_ptr(),
                NC_STRING,
                1,
                &d_x,
                &mut s_def_id
            ),
            NC_NOERR
        );
        let fill_missing = c"missing".as_ptr();
        assert_eq!(
            nc_def_var_fill(
                edit_id,
                s_def_id,
                NC_FILL,
                (&fill_missing as *const *const c_char).cast::<c_void>()
            ),
            NC_NOERR
        );

        assert_eq!(
            nc_def_var(
                edit_id,
                c"s_att".as_ptr(),
                NC_STRING,
                1,
                &d_x,
                &mut s_att_id
            ),
            NC_NOERR
        );
        let fill_na = c"NA".as_ptr();
        assert_eq!(
            nc_put_att_string(edit_id, s_att_id, c"_FillValue".as_ptr(), 1, &fill_na),
            NC_NOERR
        );
        assert_eq!(
            nc_put_att_text(edit_id, s_att_id, c"_FillValue".as_ptr(), 2, c"NA".as_ptr()),
            NC_EBADTYPE
        );

        let mut no_fill = -1;
        let mut queried_ptr: *mut c_char = ptr::null_mut();
        assert_eq!(
            nc_inq_var_fill(
                edit_id,
                s_def_id,
                &mut no_fill,
                (&mut queried_ptr as *mut *mut c_char).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(no_fill, NC_FILL);
        assert_eq!(CStr::from_ptr(queried_ptr).to_str().unwrap(), "missing");
        assert_eq!(nc_free_string(1, &mut queried_ptr), NC_NOERR);

        assert_eq!(nc_enddef(edit_id), NC_NOERR);
        assert_eq!(
            nc_put_var_float(edit_id, f32_id, [1.5_f32, 2.5, 3.5].as_ptr()),
            NC_NOERR
        );
        let idx = 1_usize;
        let ok_str = c"ok".as_ptr();
        assert_eq!(
            nc_put_var1_string(edit_id, s_def_id, &idx, &ok_str),
            NC_NOERR
        );

        // Materialized EditNc4 variables must enforce the same `_FillValue` dtype & scalar contracts.
        assert_eq!(nc_redef(edit_id), NC_NOERR);
        assert_eq!(
            nc_put_att_double(
                edit_id,
                f32_id,
                c"_FillValue".as_ptr(),
                NC_DOUBLE,
                1,
                &bad_f64
            ),
            NC_EBADTYPE
        );
        assert_eq!(
            nc_put_att_float(
                edit_id,
                f32_id,
                c"_FillValue".as_ptr(),
                NC_FLOAT,
                2,
                two_f32.as_ptr()
            ),
            NC_EINVAL
        );
        assert_eq!(
            nc_put_att_text(edit_id, s_def_id, c"_FillValue".as_ptr(), 2, c"NA".as_ptr()),
            NC_EBADTYPE
        );
        assert_eq!(nc_enddef(edit_id), NC_NOERR);
        assert_eq!(nc_close(edit_id), NC_NOERR);
    }

    let ro = open_ro(&out.path);
    // SAFETY: valid pointers and C strings on reopened file.
    unsafe {
        let mut ro_f32 = -1;
        let mut ro_s_def = -1;
        let mut ro_s_att = -1;
        assert_eq!(nc_inq_varid(ro, c"f32_v".as_ptr(), &mut ro_f32), NC_NOERR);
        assert_eq!(nc_inq_varid(ro, c"s_def".as_ptr(), &mut ro_s_def), NC_NOERR);
        assert_eq!(nc_inq_varid(ro, c"s_att".as_ptr(), &mut ro_s_att), NC_NOERR);

        let mut got_f32_fill = 0.0_f32;
        assert_eq!(
            nc_get_att_float(ro, ro_f32, c"_FillValue".as_ptr(), &mut got_f32_fill),
            NC_NOERR
        );
        assert_eq!(got_f32_fill, -999.5_f32);

        let mut att_ptr: *mut c_char = ptr::null_mut();
        assert_eq!(
            nc_get_att_string(ro, ro_s_att, c"_FillValue".as_ptr(), &mut att_ptr),
            NC_NOERR
        );
        assert_eq!(CStr::from_ptr(att_ptr).to_str().unwrap(), "NA");
        assert_eq!(nc_free_string(1, &mut att_ptr), NC_NOERR);

        let mut vals = [ptr::null_mut::<c_char>(); 3];
        assert_eq!(nc_get_var_string(ro, ro_s_def, vals.as_mut_ptr()), NC_NOERR);
        let got: Vec<String> = vals
            .iter()
            .map(|&p| CStr::from_ptr(p).to_str().unwrap().to_owned())
            .collect();
        assert_eq!(got, vec!["missing", "ok", "missing"]);
        assert_eq!(nc_free_string(vals.len(), vals.as_mut_ptr()), NC_NOERR);
        assert_eq!(nc_close(ro), NC_NOERR);
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc_open_nc_write_nc4_group_id_mapping_after_def_grp() {
    let out = fresh_output_path("nc4_edit_gid_sync");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut g1 = -1;
    let mut g2 = -1;
    let mut d1 = -1;
    let mut d2 = -1;
    let mut v1 = -1;
    let mut v2 = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_grp(ncid, c"g1".as_ptr(), &mut g1), NC_NOERR);
        assert_eq!(nc_def_grp(ncid, c"g2".as_ptr(), &mut g2), NC_NOERR);
        assert_eq!(nc_def_dim(g1, c"n1".as_ptr(), 2, &mut d1), NC_NOERR);
        assert_eq!(nc_def_dim(g2, c"n2".as_ptr(), 2, &mut d2), NC_NOERR);
        assert_eq!(
            nc_def_var(g1, c"v1".as_ptr(), NC_INT, 1, &d1, &mut v1),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(g2, c"v2".as_ptr(), NC_INT, 1, &d2, &mut v2),
            NC_NOERR
        );
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        assert_eq!(nc_put_var_int(g1, v1, [11_i32, 12].as_ptr()), NC_NOERR);
        assert_eq!(nc_put_var_int(g2, v2, [21_i32, 22].as_ptr()), NC_NOERR);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    let mut edit_id = -1;
    let mut eg1 = -1;
    let mut eg2 = -1;
    let mut esub = -1;
    let mut dsub = -1;
    let mut vsub = -1;
    let mut ev2 = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut edit_id), NC_NOERR);
        assert_eq!(nc_inq_grp_ncid(edit_id, c"g1".as_ptr(), &mut eg1), NC_NOERR);
        assert_eq!(nc_inq_grp_ncid(edit_id, c"g2".as_ptr(), &mut eg2), NC_NOERR);
        assert_eq!(nc_inq_varid(eg2, c"v2".as_ptr(), &mut ev2), NC_NOERR);

        // Append `/g1/sub` at the end of `Nc4EditSession.groups` (`gid = 3`), shifting
        // DFS snapshot group order (`/g1/sub` becomes DFS index 2, `/g2` becomes index 3).
        assert_eq!(nc_redef(edit_id), NC_NOERR);
        assert_eq!(nc_def_grp(eg1, c"sub".as_ptr(), &mut esub), NC_NOERR);
        assert_eq!(nc_def_dim(esub, c"ns".as_ptr(), 2, &mut dsub), NC_NOERR);
        assert_eq!(
            nc_def_var(esub, c"vsub".as_ptr(), NC_INT, 1, &dsub, &mut vsub),
            NC_NOERR
        );
        assert_eq!(nc_enddef(edit_id), NC_NOERR);
        assert_eq!(nc_put_var_int(esub, vsub, [31_i32, 32].as_ptr()), NC_NOERR);

        let mut got_v2 = [0_i32; 2];
        assert_eq!(nc_get_var_int(eg2, ev2, got_v2.as_mut_ptr()), NC_NOERR);
        assert_eq!(got_v2, [21, 22]);

        let mut storage = -1;
        assert_eq!(
            nc_inq_var_chunking(eg2, ev2, &mut storage, ptr::null_mut()),
            NC_NOERR
        );
        let mut shuffle = -1;
        let mut deflate = -1;
        let mut level = -1;
        assert_eq!(
            nc_inq_var_deflate(eg2, ev2, &mut shuffle, &mut deflate, &mut level),
            NC_NOERR
        );
        let mut no_fill = -1;
        let mut fill_val = 0_i32;
        assert_eq!(
            nc_inq_var_fill(
                eg2,
                ev2,
                &mut no_fill,
                (&mut fill_val as *mut i32).cast::<c_void>()
            ),
            NC_NOERR
        );
        assert_eq!(nc_close(edit_id), NC_NOERR);
    }
}

#[test]
fn edit_classic_and_nc4_strided_vars_coalesced_roundtrip() {
    fn exercise_strided(path: &Path) {
        let cpath = CString::new(path.to_str().expect("utf8 path")).expect("cstr path");
        let mut ncid = -1;
        let mut varid = -1;
        // Write a strided slab over a 4x3x4 array with trailing stride-1 axes:
        // start=[1,0,0], count=[2,3,4], stride=[2,1,1] -> writes slices [1,*,*] and [3,*,*].
        let start = [1_usize, 0_usize, 0_usize];
        let count = [2_usize, 3_usize, 4_usize];
        let stride = [2_isize, 1_isize, 1_isize];
        let payload: Vec<i32> = (100..124).collect();
        // SAFETY: valid C strings, shapes, and stack/vec buffers.
        unsafe {
            assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut ncid), NC_NOERR);
            assert_eq!(nc_inq_varid(ncid, c"cube".as_ptr(), &mut varid), NC_NOERR);
            assert_eq!(
                nc_put_vars_int(
                    ncid,
                    varid,
                    start.as_ptr(),
                    count.as_ptr(),
                    stride.as_ptr(),
                    payload.as_ptr(),
                ),
                NC_NOERR
            );
            let mut readback = vec![0_i32; payload.len()];
            assert_eq!(
                nc_get_vars_int(
                    ncid,
                    varid,
                    start.as_ptr(),
                    count.as_ptr(),
                    stride.as_ptr(),
                    readback.as_mut_ptr(),
                ),
                NC_NOERR
            );
            assert_eq!(readback, payload);

            // Also test stride [2, 2, 1] (single trailing stride-1 axis).
            let count2 = [2_usize, 2_usize, 4_usize];
            let stride2 = [2_isize, 2_isize, 1_isize];
            let mut readback2 = vec![0_i32; 16];
            assert_eq!(
                nc_get_vars_int(
                    ncid,
                    varid,
                    [1_usize, 0, 0].as_ptr(),
                    count2.as_ptr(),
                    stride2.as_ptr(),
                    readback2.as_mut_ptr(),
                ),
                NC_NOERR
            );
            let expected2: Vec<i32> = payload[0..4]
                .iter()
                .chain(&payload[8..12])
                .chain(&payload[12..16])
                .chain(&payload[20..24])
                .copied()
                .collect();
            assert_eq!(readback2, expected2);
            assert_eq!(nc_close(ncid), NC_NOERR);
        }

        let ro = open_ro(path);
        let mut ro_var = -1;
        let mut full = vec![0_i32; 48];
        // SAFETY: valid pointers.
        unsafe {
            assert_eq!(nc_inq_varid(ro, c"cube".as_ptr(), &mut ro_var), NC_NOERR);
            assert_eq!(nc_get_var_int(ro, ro_var, full.as_mut_ptr()), NC_NOERR);
            assert_eq!(nc_close(ro), NC_NOERR);
        }
        assert_eq!(&full[0..12], &(0..12).collect::<Vec<_>>()[..]);
        assert_eq!(&full[12..24], &payload[0..12]);
        assert_eq!(&full[24..36], &(24..36).collect::<Vec<_>>()[..]);
        assert_eq!(&full[36..48], &payload[12..24]);
    }

    let make_cube = |fmt: NcWriteFormat| -> Vec<u8> {
        let mut b = NcFileBuilder::new();
        let d0 = b.add_dimension("a", 4).unwrap();
        let d1 = b.add_dimension("b", 3).unwrap();
        let d2 = b.add_dimension("c", 4).unwrap();
        let v = b.add_variable::<i32>("cube", &[d0, d1, d2]).unwrap();
        let init: Vec<i32> = (0..48).collect();
        b.write_variable(v, &init).unwrap();
        b.to_vec(NcWriteOptions { format: fmt }).unwrap().1
    };

    let classic_fix = TempFixture::write("strided_classic", &make_cube(NcWriteFormat::Classic));
    exercise_strided(&classic_fix.path);

    #[cfg(feature = "netcdf4")]
    {
        let nc4_fix = TempFixture::write("strided_nc4", &make_cube(NcWriteFormat::Nc4));
        exercise_strided(&nc4_fix.path);
    }
}

#[test]
fn edit_classic_validates_fill_value_dtype_and_scalar_length() {
    for fmt in [
        NcWriteFormat::Classic,
        NcWriteFormat::Offset64,
        NcWriteFormat::Cdf5,
    ] {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 3).unwrap();
        let vf = b.add_variable::<f32>("vf", &[x]).unwrap();
        let vc = b.add_char_variable("vc", &[x]).unwrap();
        b.write_variable(vf, &[1.0_f32, 2.0, 3.0]).unwrap();
        b.write_char_variable(vc, b"abc").unwrap();
        let (_, bytes) = b.to_vec(NcWriteOptions { format: fmt }).unwrap();
        let fix = TempFixture::write("edit_classic_fill", &bytes);
        let cpath = fix.c_path();

        let mut ncid = -1;
        let mut vf_id = -1;
        let mut vc_id = -1;
        // SAFETY: valid C strings and stack storage.
        unsafe {
            assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut ncid), NC_NOERR);
            assert_eq!(nc_inq_varid(ncid, c"vf".as_ptr(), &mut vf_id), NC_NOERR);
            assert_eq!(nc_inq_varid(ncid, c"vc".as_ptr(), &mut vc_id), NC_NOERR);
            assert_eq!(nc_redef(ncid), NC_NOERR);

            let bad_f64 = -999.0_f64;
            assert_eq!(
                nc_put_att_double(ncid, vf_id, c"_FillValue".as_ptr(), NC_DOUBLE, 1, &bad_f64),
                NC_EBADTYPE
            );
            let two_f32 = [1.0_f32, 2.0];
            assert_eq!(
                nc_put_att_float(
                    ncid,
                    vf_id,
                    c"_FillValue".as_ptr(),
                    NC_FLOAT,
                    2,
                    two_f32.as_ptr()
                ),
                NC_EINVAL
            );
            assert_eq!(
                nc_put_att_float(
                    ncid,
                    vf_id,
                    c"_FillValue".as_ptr(),
                    NC_FLOAT,
                    0,
                    ptr::null()
                ),
                NC_EINVAL
            );
            assert_eq!(
                nc_put_att_text(ncid, vf_id, c"_FillValue".as_ptr(), 1, c"X".as_ptr()),
                NC_EBADTYPE
            );
            assert_eq!(
                nc_put_att_text(ncid, vc_id, c"_FillValue".as_ptr(), 2, c"XY".as_ptr()),
                NC_EINVAL
            );

            // Matching scalar `_FillValue` and global `_FillValue` remain valid.
            let good_f32 = -99.5_f32;
            assert_eq!(
                nc_put_att_float(ncid, vf_id, c"_FillValue".as_ptr(), NC_FLOAT, 1, &good_f32),
                NC_NOERR
            );
            assert_eq!(
                nc_put_att_text(ncid, vc_id, c"_FillValue".as_ptr(), 1, c"Z".as_ptr()),
                NC_NOERR
            );
            let g_vals = [1_i32, 2];
            assert_eq!(
                nc_put_att_int(
                    ncid,
                    NC_GLOBAL,
                    c"_FillValue".as_ptr(),
                    NC_INT,
                    2,
                    g_vals.as_ptr()
                ),
                NC_NOERR
            );

            assert_eq!(nc_enddef(ncid), NC_NOERR);
            assert_eq!(nc_close(ncid), NC_NOERR);
        }
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc_inq_var_chunking_reports_nc_chunked_for_implicitly_chunked_nc4_vars() {
    let out = fresh_output_path("nc4_implicit_chunking");
    let cpath = out.c_path();
    let mut ncid = -1;
    let mut tdim = -1;
    let mut fdim = -1;
    let mut vt = -1;
    let mut vf = -1;
    let mut vt2 = -1;
    let mut vc = -1;

    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(
            nc_create(cpath.as_ptr(), NC_NETCDF4 | NC_CLOBBER, &mut ncid),
            NC_NOERR
        );
        assert_eq!(nc_def_dim(ncid, c"t".as_ptr(), 0, &mut tdim), NC_NOERR);
        assert_eq!(nc_def_dim(ncid, c"f".as_ptr(), 10, &mut fdim), NC_NOERR);
        assert_eq!(
            nc_def_var(ncid, c"vt".as_ptr(), NC_FLOAT, 1, &tdim, &mut vt),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"vf".as_ptr(), NC_FLOAT, 1, &fdim, &mut vf),
            NC_NOERR
        );
        assert_eq!(nc_def_var_deflate(ncid, vf, 0, 1, 4), NC_NOERR);
        let dims2 = [tdim, fdim];
        assert_eq!(
            nc_def_var(ncid, c"vt2".as_ptr(), NC_INT, 2, dims2.as_ptr(), &mut vt2),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(ncid, c"vc".as_ptr(), NC_INT, 1, &fdim, &mut vc),
            NC_NOERR
        );

        let check_write_handle = |h: c_int| {
            let mut st = -1;
            let mut c1 = [0usize; 1];
            assert_eq!(
                nc_inq_var_chunking(h, vt, &mut st, c1.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!((st, c1), (NC_CHUNKED, [1024]));

            st = -1;
            c1 = [0];
            assert_eq!(
                nc_inq_var_chunking(h, vf, &mut st, c1.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!((st, c1), (NC_CHUNKED, [10]));

            let mut c2 = [0usize; 2];
            st = -1;
            assert_eq!(
                nc_inq_var_chunking(h, vt2, &mut st, c2.as_mut_ptr()),
                NC_NOERR
            );
            assert_eq!((st, c2), (NC_CHUNKED, [1, 10]));

            st = -1;
            assert_eq!(
                nc_inq_var_chunking(h, vc, &mut st, ptr::null_mut()),
                NC_NOERR
            );
            assert_eq!(st, NC_CONTIGUOUS);
        };

        check_write_handle(ncid);
        assert_eq!(nc_enddef(ncid), NC_NOERR);
        check_write_handle(ncid);
        assert_eq!(
            nc_put_vara_float(
                ncid,
                vt,
                [0usize].as_ptr(),
                [1usize].as_ptr(),
                [1.0_f32].as_ptr()
            ),
            NC_NOERR
        );
        assert_eq!(nc_put_var_float(ncid, vf, [0.0_f32; 10].as_ptr()), NC_NOERR);
        assert_eq!(
            nc_put_vara_int(
                ncid,
                vt2,
                [0usize, 0].as_ptr(),
                [1usize, 10].as_ptr(),
                [0_i32; 10].as_ptr()
            ),
            NC_NOERR
        );
        assert_eq!(nc_put_var_int(ncid, vc, [0_i32; 10].as_ptr()), NC_NOERR);
        check_write_handle(ncid);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }

    // Reopen read-only and verify on-disk storage matches live Write handle inquiry.
    let rncid = open_ro(&out.path);
    // SAFETY: valid pointers on reopened read handle.
    unsafe {
        let mut r_vt = -1;
        let mut r_vf = -1;
        let mut r_vt2 = -1;
        let mut r_vc = -1;
        assert_eq!(nc_inq_varid(rncid, c"vt".as_ptr(), &mut r_vt), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"vf".as_ptr(), &mut r_vf), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"vt2".as_ptr(), &mut r_vt2), NC_NOERR);
        assert_eq!(nc_inq_varid(rncid, c"vc".as_ptr(), &mut r_vc), NC_NOERR);
        let mut st = -1;
        let mut c1 = [0usize; 1];
        assert_eq!(
            nc_inq_var_chunking(rncid, r_vt, &mut st, c1.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c1), (NC_CHUNKED, [1024]));
        assert_eq!(
            nc_inq_var_chunking(rncid, r_vf, &mut st, c1.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c1), (NC_CHUNKED, [10]));
        let mut c2 = [0usize; 2];
        assert_eq!(
            nc_inq_var_chunking(rncid, r_vt2, &mut st, c2.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c2), (NC_CHUNKED, [1, 10]));
        assert_eq!(
            nc_inq_var_chunking(rncid, r_vc, &mut st, ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(st, NC_CONTIGUOUS);
        assert_eq!(nc_close(rncid), NC_NOERR);
    }

    // Pending variables added under `NC_WRITE` (`EditNc4`) must report the same before `nc_enddef`.
    let mut edit_id = -1;
    let mut e_t = -1;
    let mut e_f = -1;
    let mut p_vt = -1;
    let mut p_vf = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut edit_id), NC_NOERR);
        assert_eq!(nc_inq_dimid(edit_id, c"t".as_ptr(), &mut e_t), NC_NOERR);
        assert_eq!(nc_inq_dimid(edit_id, c"f".as_ptr(), &mut e_f), NC_NOERR);
        assert_eq!(nc_redef(edit_id), NC_NOERR);
        assert_eq!(
            nc_def_var(edit_id, c"pvt".as_ptr(), NC_FLOAT, 1, &e_t, &mut p_vt),
            NC_NOERR
        );
        assert_eq!(
            nc_def_var(edit_id, c"pvf".as_ptr(), NC_FLOAT, 1, &e_f, &mut p_vf),
            NC_NOERR
        );
        assert_eq!(nc_def_var_deflate(edit_id, p_vf, 1, 1, 3), NC_NOERR);

        let mut st = -1;
        let mut c1 = [0usize; 1];
        assert_eq!(
            nc_inq_var_chunking(edit_id, p_vt, &mut st, c1.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c1), (NC_CHUNKED, [1024]));

        st = -1;
        c1 = [0];
        assert_eq!(
            nc_inq_var_chunking(edit_id, p_vf, &mut st, c1.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c1), (NC_CHUNKED, [10]));

        assert_eq!(nc_enddef(edit_id), NC_NOERR);
        st = -1;
        c1 = [0];
        assert_eq!(
            nc_inq_var_chunking(edit_id, p_vt, &mut st, c1.as_mut_ptr()),
            NC_NOERR
        );
        assert_eq!((st, c1), (NC_CHUNKED, [1024]));
        assert_eq!(nc_close(edit_id), NC_NOERR);
    }

    // Classic unlimited variable remains NC_CONTIGUOUS on Write handle.
    let classic_out = fresh_output_path("classic_unlim_contig");
    let ccpath = classic_out.c_path();
    let mut cncid = -1;
    let mut ctdim = -1;
    let mut cvt = -1;
    // SAFETY: valid C strings and stack pointers.
    unsafe {
        assert_eq!(nc_create(ccpath.as_ptr(), NC_CLOBBER, &mut cncid), NC_NOERR);
        assert_eq!(nc_def_dim(cncid, c"t".as_ptr(), 0, &mut ctdim), NC_NOERR);
        assert_eq!(
            nc_def_var(cncid, c"vt".as_ptr(), NC_FLOAT, 1, &ctdim, &mut cvt),
            NC_NOERR
        );
        let mut st = -1;
        assert_eq!(
            nc_inq_var_chunking(cncid, cvt, &mut st, ptr::null_mut()),
            NC_NOERR
        );
        assert_eq!(st, NC_CONTIGUOUS);
        assert_eq!(nc_close(cncid), NC_NOERR);
    }
}

#[test]
fn hdf4_readonly_open_and_extended_format_code() {
    // Minimal standalone DFTAG_NDG HDF4-SD with 1D f32[3] = [1.5, -2.5, 4.25]
    let mut payloads: Vec<(u16, u16, Vec<u8>)> = Vec::with_capacity(5);
    payloads.push((106, 1, vec![0, 5, 32, 1])); // DFNT_FLOAT32 BE
    let mut sdd = Vec::new();
    sdd.extend_from_slice(&1u16.to_be_bytes());
    sdd.extend_from_slice(&3u32.to_be_bytes());
    sdd.extend_from_slice(&106u16.to_be_bytes());
    sdd.extend_from_slice(&1u16.to_be_bytes());
    sdd.extend_from_slice(&106u16.to_be_bytes());
    sdd.extend_from_slice(&0u16.to_be_bytes());
    payloads.push((701, 1, sdd));
    let mut raw = Vec::new();
    for v in [1.5_f32, -2.5_f32, 4.25_f32] {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    payloads.push((702, 1, raw));
    payloads.push((704, 1, b"temp\0x\0".to_vec()));
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    payloads.push((720, 1, ndg));

    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
    file_bytes.extend_from_slice(&(payloads.len() as u16).to_be_bytes());
    file_bytes.extend_from_slice(&0u32.to_be_bytes());
    let dd_start = file_bytes.len();
    file_bytes.resize(dd_start + payloads.len() * 12, 0);
    for (i, (t, r, data)) in payloads.into_iter().enumerate() {
        let off = file_bytes.len() as u32;
        let len = data.len() as u32;
        file_bytes.extend_from_slice(&data);
        let slot = dd_start + i * 12;
        file_bytes[slot..slot + 2].copy_from_slice(&t.to_be_bytes());
        file_bytes[slot + 2..slot + 4].copy_from_slice(&r.to_be_bytes());
        file_bytes[slot + 4..slot + 8].copy_from_slice(&off.to_be_bytes());
        file_bytes[slot + 8..slot + 12].copy_from_slice(&len.to_be_bytes());
    }

    let fixture = TempFixture::write("hdf4_readonly", &file_bytes);
    let cpath = fixture.c_path();
    let mut ncid = -1;
    // SAFETY: valid C string and stack output pointers.
    unsafe {
        assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut ncid), NC_EPERM);
        assert_eq!(nc_open(cpath.as_ptr(), NC_NOWRITE, &mut ncid), NC_NOERR);

        let mut fmt = -1;
        assert_eq!(nc_inq_format(ncid, &mut fmt), NC_NOERR);
        assert_eq!(fmt, NC_FORMAT_NETCDF4);

        let mut fmt_ext = -1;
        let mut mode = -1;
        assert_eq!(
            nc_inq_format_extended(ncid, &mut fmt_ext, &mut mode),
            NC_NOERR
        );
        assert_eq!(fmt_ext, NC_FORMATX_NC_HDF4);
        assert_eq!(mode, NC_NOWRITE);

        let mut varid = -1;
        assert_eq!(nc_inq_varid(ncid, c"temp".as_ptr(), &mut varid), NC_NOERR);
        let mut out = [0.0_f32; 3];
        assert_eq!(nc_get_var_float(ncid, varid, out.as_mut_ptr()), NC_NOERR);
        assert_eq!(out, [1.5, -2.5, 4.25]);
        assert_eq!(nc_close(ncid), NC_NOERR);
    }
}
