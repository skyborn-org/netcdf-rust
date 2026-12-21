#![no_main]

use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::io::Write;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use libfuzzer_sys::fuzz_target;
use netcdf_reader::{NcFile, NcOpenOptions, NcType, SecurityLimits};
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

const MAX_INPUT_BYTES: usize = 1 << 16;
const MAX_ELEMENTS: u64 = 4096;
const NC_NOWRITE: c_int = 0;
const NC_NOERR: c_int = 0;
const NC_MAX_NAME: usize = 256;
const NC_BYTE: c_int = 1;
const NC_SHORT: c_int = 3;
const NC_INT: c_int = 4;
const NC_FLOAT: c_int = 5;
const NC_DOUBLE: c_int = 6;
const NC_UBYTE: c_int = 7;
const NC_USHORT: c_int = 8;
const NC_UINT: c_int = 9;

static FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[link(name = "netcdf")]
extern "C" {
    fn nc_open(path: *const c_char, mode: c_int, ncidp: *mut c_int) -> c_int;
    fn nc_close(ncid: c_int) -> c_int;
    fn nc_inq_ndims(ncid: c_int, ndimsp: *mut c_int) -> c_int;
    fn nc_inq_nvars(ncid: c_int, nvarsp: *mut c_int) -> c_int;
    fn nc_inq_dim(ncid: c_int, dimid: c_int, name: *mut c_char, lenp: *mut usize) -> c_int;
    fn nc_inq_dimlen(ncid: c_int, dimid: c_int, lenp: *mut usize) -> c_int;
    fn nc_inq_varname(ncid: c_int, varid: c_int, name: *mut c_char) -> c_int;
    fn nc_inq_vartype(ncid: c_int, varid: c_int, xtypep: *mut c_int) -> c_int;
    fn nc_inq_varndims(ncid: c_int, varid: c_int, ndimsp: *mut c_int) -> c_int;
    fn nc_inq_vardimid(ncid: c_int, varid: c_int, dimidp: *mut c_int) -> c_int;
    fn nc_get_var_double(ncid: c_int, varid: c_int, ip: *mut f64) -> c_int;
}

fn expected_c_xtype(dtype: &NcType) -> Option<c_int> {
    match dtype {
        NcType::Byte => Some(NC_BYTE),
        NcType::Short => Some(NC_SHORT),
        NcType::Int => Some(NC_INT),
        NcType::Float => Some(NC_FLOAT),
        NcType::Double => Some(NC_DOUBLE),
        NcType::UByte => Some(NC_UBYTE),
        NcType::UShort => Some(NC_USHORT),
        NcType::UInt => Some(NC_UINT),
        _ => None,
    }
}

struct TempNetcdfFile {
    path: std::path::PathBuf,
}

impl TempNetcdfFile {
    fn write(bytes: &[u8]) -> Option<Self> {
        let id = FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::var_os("NETCDF_DIFF_FUZZ_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("nc_diff_{}_{}.nc", std::process::id(), id));
        let mut f = std::fs::File::create(&path).ok()?;
        f.write_all(bytes).ok()?;
        Some(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempNetcdfFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn verify_equal_f64_slice(label: &str, rust_vals: &[f64], c_vals: &[f64]) {
    assert_eq!(
        rust_vals.len(),
        c_vals.len(),
        "differential length mismatch for {label}: rust={} vs libnetcdf={}",
        rust_vals.len(),
        c_vals.len()
    );
    for (idx, (&rv, &cv)) in rust_vals.iter().zip(c_vals.iter()).enumerate() {
        let match_ok = if rv.is_nan() && cv.is_nan() {
            true
        } else {
            rv.to_bits() == cv.to_bits()
        };
        assert!(
            match_ok,
            "differential value mismatch for {label}[{idx}]: rust={rv} ({:#x}) vs libnetcdf={cv} ({:#x})",
            rv.to_bits(),
            cv.to_bits()
        );
    }
}

fn compare_with_libnetcdf(bytes: &[u8]) {
    let opts = NcOpenOptions::default().with_security_limits(SecurityLimits::untrusted());
    let Ok(rust_file) = NcFile::from_bytes_with_options(bytes, opts) else {
        return;
    };
    let Some(tmp) = TempNetcdfFile::write(bytes) else {
        return;
    };
    let Some(c_path) = tmp.path().to_str().and_then(|s| CString::new(s).ok()) else {
        return;
    };

    let mut ncid: c_int = -1;
    // SAFETY: `c_path` is NUL-terminated and `ncid` is a valid mutable output slot.
    let status = unsafe { nc_open(c_path.as_ptr(), NC_NOWRITE, &mut ncid) };
    if status != NC_NOERR {
        return;
    }

    let mut ndims: c_int = 0;
    let mut nvars: c_int = 0;
    // SAFETY: `ncid` is an open handle from `nc_open` and output pointers are valid.
    let dims_ok = unsafe { nc_inq_ndims(ncid, &mut ndims) } == NC_NOERR;
    // SAFETY: `ncid` is an open handle from `nc_open` and output pointers are valid.
    let vars_ok = unsafe { nc_inq_nvars(ncid, &mut nvars) } == NC_NOERR;
    if dims_ok && vars_ok {
        if let Ok(rust_dims) = rust_file.dimensions() {
            assert_eq!(
                rust_dims.len(),
                ndims.max(0) as usize,
                "differential dim count mismatch: rust={} vs libnetcdf={ndims}",
                rust_dims.len()
            );
            for dimid in 0..ndims {
                let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
                let mut len: usize = 0;
                // SAFETY: `name_buf` holds `NC_MAX_NAME + 1` bytes and `len` is valid.
                if unsafe { nc_inq_dim(ncid, dimid, name_buf.as_mut_ptr(), &mut len) } == NC_NOERR {
                    // SAFETY: libnetcdf NUL-terminates `name_buf` on `NC_NOERR`.
                    let cname = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    let rdim = rust_dims.iter().find(|d| d.name == cname);
                    assert_eq!(
                        rdim.map(|d| d.size),
                        Some(len as u64),
                        "differential dimension '{cname}' size mismatch"
                    );
                }
            }
        }
        if let Ok(rust_vars) = rust_file.variables() {
            assert_eq!(
                rust_vars.len(),
                nvars.max(0) as usize,
                "differential var count mismatch: rust={} vs libnetcdf={nvars}",
                rust_vars.len()
            );
            let mut seen_vars = HashSet::new();
            for varid in 0..nvars {
                let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
                // SAFETY: `name_buf` holds `NC_MAX_NAME + 1` bytes.
                if unsafe { nc_inq_varname(ncid, varid, name_buf.as_mut_ptr()) } != NC_NOERR {
                    continue;
                }
                // SAFETY: libnetcdf NUL-terminates `name_buf` on `NC_NOERR`.
                let vname = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                if !seen_vars.insert(vname.clone()) {
                    continue;
                }
                if rust_vars.iter().filter(|v| v.name == vname).count() != 1 {
                    continue;
                }
                let Some(rvar) = rust_vars.iter().find(|v| v.name == vname) else {
                    continue;
                };
                let Some(expected_xtype) = expected_c_xtype(&rvar.dtype) else {
                    continue;
                };
                let mut c_xtype: c_int = 0;
                // SAFETY: `ncid` and `varid` are valid and `c_xtype` is a valid output slot.
                if unsafe { nc_inq_vartype(ncid, varid, &mut c_xtype) } != NC_NOERR {
                    continue;
                }
                if c_xtype != expected_xtype {
                    continue;
                }
                let mut c_ndims: c_int = -1;
                // SAFETY: `ncid` and `varid` are valid and `c_ndims` is a valid output slot.
                if unsafe { nc_inq_varndims(ncid, varid, &mut c_ndims) } != NC_NOERR || c_ndims < 0
                {
                    continue;
                }
                let c_rank = c_ndims as usize;
                let mut dimids = vec![0 as c_int; c_rank];
                if c_rank > 0 {
                    // SAFETY: `dimids` has capacity for `c_rank` dimension IDs.
                    if unsafe { nc_inq_vardimid(ncid, varid, dimids.as_mut_ptr()) } != NC_NOERR {
                        continue;
                    }
                }
                let mut c_shape = Vec::with_capacity(c_rank);
                let mut dim_ok = true;
                for dimid in dimids {
                    let mut dlen: usize = 0;
                    // SAFETY: `ncid` is open and `dlen` is a valid mutable output slot.
                    if unsafe { nc_inq_dimlen(ncid, dimid, &mut dlen) } != NC_NOERR {
                        dim_ok = false;
                        break;
                    }
                    c_shape.push(dlen as u64);
                }
                if !dim_ok {
                    continue;
                }
                assert_eq!(
                    rvar.shape(),
                    c_shape.as_slice(),
                    "differential variable '{vname}' shape mismatch"
                );
                let Some(c_elems) = c_shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
                else {
                    continue;
                };
                let Ok(elems) = rvar.num_elements() else {
                    continue;
                };
                assert_eq!(
                    elems, c_elems,
                    "differential element count mismatch for '{vname}'"
                );
                if c_elems == 0 || c_elems > MAX_ELEMENTS {
                    continue;
                }
                let Ok(rust_arr) = rust_file.read_variable::<f64>(&vname) else {
                    continue;
                };
                let mut c_vals = vec![0.0_f64; c_elems as usize];
                // SAFETY: `c_vals` is sized to `libnetcdf`'s verified `c_shape` element count `c_elems`
                // and `c_xtype` was verified to be a matching numeric type.
                let rd = unsafe { nc_get_var_double(ncid, varid, c_vals.as_mut_ptr()) };
                if rd == NC_NOERR {
                    if let Some(rust_slice) = rust_arr.as_slice() {
                        verify_equal_f64_slice(&vname, rust_slice, &c_vals);
                    }
                }
            }
        }
    }

    // SAFETY: `ncid` was opened successfully by `nc_open` and is closed exactly once.
    let _ = unsafe { nc_close(ncid) };
}

fn mutate_and_compare(data: &[u8]) {
    if data.len() < 4 || data.len() > MAX_INPUT_BYTES {
        return;
    }
    if data[0] & 1 == 0 {
        compare_with_libnetcdf(data);
        return;
    }
    let fmt = match data[1] % 4 {
        0 => NcWriteFormat::Classic,
        1 => NcWriteFormat::Offset64,
        2 => NcWriteFormat::Cdf5,
        _ => NcWriteFormat::Nc4,
    };
    let len = 1 + u64::from(data[2]) % 64;
    let mut b = NcFileBuilder::new();
    let Ok(dim) = b.add_dimension("x", len) else {
        return;
    };
    let Ok(v) = b.add_variable::<f64>("v", &[dim]) else {
        return;
    };
    let vals: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25).collect();
    if b.write_variable(v, &vals).is_err() {
        return;
    }
    let Ok((_, mut bytes)) = b.to_vec(NcWriteOptions { format: fmt }) else {
        return;
    };
    for pair in data[3..].chunks_exact(3) {
        let pos = (usize::from(pair[0]) << 8 | usize::from(pair[1])) % bytes.len();
        if let Some(byte) = bytes.get_mut(pos) {
            *byte ^= pair[2];
        }
    }
    compare_with_libnetcdf(&bytes);
}

fuzz_target!(|data: &[u8]| {
    mutate_and_compare(data);
});
