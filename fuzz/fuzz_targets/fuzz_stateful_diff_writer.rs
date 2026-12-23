#![no_main]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use libfuzzer_sys::fuzz_target;
use netcdf_reader::{NcFile, NcOpenOptions, SecurityLimits};
use netcdf_writer::{
    verify_hdf5_path, AppendVarSlice, AppendVariableSpec, ClassicEnddefParams, ClassicFileEditor,
    ClassicRecordSlice, LayoutHints, Nc4Appender, NcArchivalProfile, NcAttrValue, NcAttribute,
    NcFileBuilder, NcGroup, NcType, NcWriteFormat, NcWriteOptions,
};

const MAX_INPUT_BYTES: usize = 1 << 16;
const MAX_STEPS: usize = 16;
const MAX_DIM_LEN: u64 = 12;

const NC_CLOBBER: c_int = 0x0000;
const NC_NOWRITE: c_int = 0x0000;
const NC_WRITE: c_int = 0x0001;
const NC_CLASSIC_MODEL: c_int = 0x0100;
const NC_64BIT_OFFSET: c_int = 0x0200;
const NC_NETCDF4: c_int = 0x1000;
const NC_64BIT_DATA: c_int = 0x0020;
const NC_NOERR: c_int = 0;
const NC_ENOTINDEFINE: c_int = -38;
const NC_EINDEFINE: c_int = -39;
const NC_GLOBAL: c_int = -1;
const NC_UNLIMITED: usize = 0;
const NC_MAX_NAME: usize = 256;
const NC_CHAR: c_int = 2;
const NC_DOUBLE: c_int = 6;
const NC_CHUNKED: c_int = 0;
const NC_CONTIGUOUS: c_int = 1;
const NC_FLETCHER32: c_int = 1;

static RUN_COUNTER: AtomicU64 = AtomicU64::new(0);

#[link(name = "netcdf")]
extern "C" {
    fn nc_create(path: *const c_char, cmode: c_int, ncidp: *mut c_int) -> c_int;
    fn nc_open(path: *const c_char, mode: c_int, ncidp: *mut c_int) -> c_int;
    fn nc_close(ncid: c_int) -> c_int;
    fn nc_redef(ncid: c_int) -> c_int;
    fn nc_enddef(ncid: c_int) -> c_int;
    fn nc_def_grp(parent_ncid: c_int, name: *const c_char, new_ncidp: *mut c_int) -> c_int;
    fn nc_inq_grps(ncid: c_int, numgrps: *mut c_int, ncids: *mut c_int) -> c_int;
    fn nc_inq_grpname(ncid: c_int, name: *mut c_char) -> c_int;
    fn nc_def_dim(ncid: c_int, name: *const c_char, len: usize, idp: *mut c_int) -> c_int;
    fn nc_inq_dimid(ncid: c_int, name: *const c_char, idp: *mut c_int) -> c_int;
    fn nc_rename_dim(ncid: c_int, dimid: c_int, name: *const c_char) -> c_int;
    fn nc_def_var(
        ncid: c_int,
        name: *const c_char,
        xtype: c_int,
        ndims: c_int,
        dimidsp: *const c_int,
        varidp: *mut c_int,
    ) -> c_int;
    fn nc_inq_varid(ncid: c_int, name: *const c_char, varidp: *mut c_int) -> c_int;
    fn nc_rename_var(ncid: c_int, varid: c_int, name: *const c_char) -> c_int;
    fn nc_def_var_chunking(
        ncid: c_int,
        varid: c_int,
        storage: c_int,
        chunksizesp: *const usize,
    ) -> c_int;
    fn nc_def_var_deflate(
        ncid: c_int,
        varid: c_int,
        shuffle: c_int,
        deflate: c_int,
        deflate_level: c_int,
    ) -> c_int;
    fn nc_def_var_fletcher32(ncid: c_int, varid: c_int, fletcher32: c_int) -> c_int;
    fn nc_put_var_double(ncid: c_int, varid: c_int, op: *const f64) -> c_int;
    fn nc_put_vara_double(
        ncid: c_int,
        varid: c_int,
        startp: *const usize,
        countp: *const usize,
        op: *const f64,
    ) -> c_int;
    fn nc_put_vars_double(
        ncid: c_int,
        varid: c_int,
        startp: *const usize,
        countp: *const usize,
        stridep: *const isize,
        op: *const f64,
    ) -> c_int;
    fn nc_put_att_text(
        ncid: c_int,
        varid: c_int,
        name: *const c_char,
        len: usize,
        op: *const c_char,
    ) -> c_int;
    fn nc_put_att_double(
        ncid: c_int,
        varid: c_int,
        name: *const c_char,
        xtype: c_int,
        len: usize,
        op: *const f64,
    ) -> c_int;
    fn nc_del_att(ncid: c_int, varid: c_int, name: *const c_char) -> c_int;
    fn nc_rename_att(
        ncid: c_int,
        varid: c_int,
        name: *const c_char,
        newname: *const c_char,
    ) -> c_int;
    fn nc_inq_ndims(ncid: c_int, ndimsp: *mut c_int) -> c_int;
    fn nc_inq_nvars(ncid: c_int, nvarsp: *mut c_int) -> c_int;
    fn nc_inq_natts(ncid: c_int, nattsp: *mut c_int) -> c_int;
    fn nc_inq_dim(ncid: c_int, dimid: c_int, name: *mut c_char, lenp: *mut usize) -> c_int;
    fn nc_inq_dimlen(ncid: c_int, dimid: c_int, lenp: *mut usize) -> c_int;
    fn nc_inq_varname(ncid: c_int, varid: c_int, name: *mut c_char) -> c_int;
    fn nc_inq_varndims(ncid: c_int, varid: c_int, ndimsp: *mut c_int) -> c_int;
    fn nc_inq_vardimid(ncid: c_int, varid: c_int, dimidp: *mut c_int) -> c_int;
    fn nc_inq_varnatts(ncid: c_int, varid: c_int, nattsp: *mut c_int) -> c_int;
    fn nc_inq_attname(ncid: c_int, varid: c_int, attnum: c_int, name: *mut c_char) -> c_int;
    fn nc_inq_att(
        ncid: c_int,
        varid: c_int,
        name: *const c_char,
        xtypep: *mut c_int,
        lenp: *mut usize,
    ) -> c_int;
    fn nc_get_att_text(ncid: c_int, varid: c_int, name: *const c_char, ip: *mut c_char) -> c_int;
    fn nc_get_att_double(ncid: c_int, varid: c_int, name: *const c_char, ip: *mut f64) -> c_int;
    fn nc_get_var_double(ncid: c_int, varid: c_int, ip: *mut f64) -> c_int;
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("fuzz identifier contains NUL")
}

fn c_create(path: &Path, cmode: c_int) -> c_int {
    let cp = cstr(path.to_str().expect("UTF-8 path"));
    let mut ncid: c_int = -1;
    // SAFETY: `cp` is NUL-terminated and `ncid` is a valid mutable output slot.
    let rc = unsafe { nc_create(cp.as_ptr(), cmode, &mut ncid) };
    assert_eq!(rc, NC_NOERR, "nc_create failed for {}", path.display());
    ncid
}

fn c_open(path: &Path, mode: c_int) -> c_int {
    let cp = cstr(path.to_str().expect("UTF-8 path"));
    let mut ncid: c_int = -1;
    // SAFETY: `cp` is NUL-terminated and `ncid` is a valid mutable output slot.
    let rc = unsafe { nc_open(cp.as_ptr(), mode, &mut ncid) };
    assert_eq!(rc, NC_NOERR, "nc_open failed for {}", path.display());
    ncid
}

fn c_close(ncid: c_int) {
    // SAFETY: `ncid` is an open libnetcdf handle closed exactly once.
    let rc = unsafe { nc_close(ncid) };
    assert_eq!(rc, NC_NOERR, "nc_close failed");
}

fn c_redef(ncid: c_int) {
    // SAFETY: `ncid` is an open writable NetCDF handle.
    let rc = unsafe { nc_redef(ncid) };
    assert!(
        rc == NC_NOERR || rc == NC_EINDEFINE,
        "nc_redef failed with {rc}"
    );
}

fn c_enddef(ncid: c_int) {
    // SAFETY: `ncid` is an open NetCDF handle transitioning from define mode to data mode.
    let rc = unsafe { nc_enddef(ncid) };
    assert!(
        rc == NC_NOERR || rc == NC_ENOTINDEFINE,
        "nc_enddef failed with {rc}"
    );
}

fn c_def_grp(parent: c_int, name: &str) -> c_int {
    let cn = cstr(name);
    let mut gid: c_int = -1;
    // SAFETY: `parent` is open, `cn` is NUL-terminated, and `gid` is valid.
    let rc = unsafe { nc_def_grp(parent, cn.as_ptr(), &mut gid) };
    assert_eq!(rc, NC_NOERR, "nc_def_grp({name}) failed");
    gid
}

fn c_def_dim(ncid: c_int, name: &str, len: usize) -> c_int {
    let cn = cstr(name);
    let mut did: c_int = -1;
    // SAFETY: `ncid` is open, `cn` is NUL-terminated, and `did` is valid.
    let rc = unsafe { nc_def_dim(ncid, cn.as_ptr(), len, &mut did) };
    assert_eq!(rc, NC_NOERR, "nc_def_dim({name}) failed");
    did
}

fn c_inq_dimid(ncid: c_int, name: &str) -> c_int {
    let cn = cstr(name);
    let mut did: c_int = -1;
    // SAFETY: `ncid` is open, `cn` is NUL-terminated, and `did` is valid.
    let rc = unsafe { nc_inq_dimid(ncid, cn.as_ptr(), &mut did) };
    assert_eq!(rc, NC_NOERR, "nc_inq_dimid({name}) failed");
    did
}

fn c_rename_dim(ncid: c_int, dimid: c_int, name: &str) {
    let cn = cstr(name);
    // SAFETY: `ncid` and `dimid` are valid and `cn` is NUL-terminated.
    let rc = unsafe { nc_rename_dim(ncid, dimid, cn.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_rename_dim({name}) failed");
}

fn c_def_var(ncid: c_int, name: &str, xtype: c_int, dims: &[c_int]) -> c_int {
    let cn = cstr(name);
    let mut vid: c_int = -1;
    // SAFETY: `dims` contains `dims.len()` valid dimension IDs.
    let rc = unsafe {
        nc_def_var(
            ncid,
            cn.as_ptr(),
            xtype,
            dims.len() as c_int,
            dims.as_ptr(),
            &mut vid,
        )
    };
    assert_eq!(rc, NC_NOERR, "nc_def_var({name}) failed");
    vid
}

fn c_inq_varid(ncid: c_int, name: &str) -> c_int {
    let cn = cstr(name);
    let mut vid: c_int = -1;
    // SAFETY: `ncid` is open, `cn` is NUL-terminated, and `vid` is valid.
    let rc = unsafe { nc_inq_varid(ncid, cn.as_ptr(), &mut vid) };
    assert_eq!(rc, NC_NOERR, "nc_inq_varid({name}) failed");
    vid
}

fn c_rename_var(ncid: c_int, varid: c_int, name: &str) {
    let cn = cstr(name);
    // SAFETY: `ncid` and `varid` are valid and `cn` is NUL-terminated.
    let rc = unsafe { nc_rename_var(ncid, varid, cn.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_rename_var({name}) failed");
}

fn c_def_chunking(ncid: c_int, varid: c_int, chunks: Option<&[usize]>) {
    // SAFETY: `chunks` matches the variable rank when `Some`, or NULL for contiguous storage.
    let rc = unsafe {
        match chunks {
            Some(c) => nc_def_var_chunking(ncid, varid, NC_CHUNKED, c.as_ptr()),
            None => nc_def_var_chunking(ncid, varid, NC_CONTIGUOUS, std::ptr::null()),
        }
    };
    assert_eq!(rc, NC_NOERR, "nc_def_var_chunking failed");
}

fn c_def_deflate(ncid: c_int, varid: c_int, shuffle: bool, level: c_int) {
    // SAFETY: `ncid` and `varid` are valid NetCDF-4 handles.
    let rc = unsafe { nc_def_var_deflate(ncid, varid, c_int::from(shuffle), 1, level) };
    assert_eq!(rc, NC_NOERR, "nc_def_var_deflate failed");
}

fn c_def_fletcher32(ncid: c_int, varid: c_int) {
    // SAFETY: `ncid` and `varid` are valid NetCDF-4 handles.
    let rc = unsafe { nc_def_var_fletcher32(ncid, varid, NC_FLETCHER32) };
    assert_eq!(rc, NC_NOERR, "nc_def_var_fletcher32 failed");
}

fn c_put_var_f64(ncid: c_int, varid: c_int, vals: &[f64]) {
    // SAFETY: `vals` holds the exact element count for the variable.
    let rc = unsafe { nc_put_var_double(ncid, varid, vals.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_put_var_double failed");
}

fn c_put_vara_f64(ncid: c_int, varid: c_int, start: &[usize], count: &[usize], vals: &[f64]) {
    assert_eq!(start.len(), count.len());
    // SAFETY: `start` and `count` match variable rank and `vals` matches product of `count`.
    let rc =
        unsafe { nc_put_vara_double(ncid, varid, start.as_ptr(), count.as_ptr(), vals.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_put_vara_double failed");
}

fn c_put_vars_f64(
    ncid: c_int,
    varid: c_int,
    start: &[usize],
    count: &[usize],
    stride: &[isize],
    vals: &[f64],
) {
    assert_eq!(start.len(), count.len());
    assert_eq!(start.len(), stride.len());
    // SAFETY: `start`, `count`, `stride` match variable rank and `vals` matches product of `count`.
    let rc = unsafe {
        nc_put_vars_double(
            ncid,
            varid,
            start.as_ptr(),
            count.as_ptr(),
            stride.as_ptr(),
            vals.as_ptr(),
        )
    };
    assert_eq!(rc, NC_NOERR, "nc_put_vars_double failed");
}

fn c_put_text_attr(ncid: c_int, varid: c_int, name: &str, text: &str) {
    let cname = cstr(name);
    // SAFETY: `ncid` is open, `cname` is NUL-terminated, and `text` has length `text.len()`.
    let rc = unsafe {
        nc_put_att_text(
            ncid,
            varid,
            cname.as_ptr(),
            text.len(),
            text.as_ptr().cast::<c_char>(),
        )
    };
    assert_eq!(rc, NC_NOERR, "nc_put_att_text({name}) failed");
}

fn c_put_f64_attr(ncid: c_int, varid: c_int, name: &str, vals: &[f64]) {
    let cname = cstr(name);
    // SAFETY: `ncid` is open, `cname` is NUL-terminated, and `vals` has length `vals.len()`.
    let rc = unsafe {
        nc_put_att_double(
            ncid,
            varid,
            cname.as_ptr(),
            NC_DOUBLE,
            vals.len(),
            vals.as_ptr(),
        )
    };
    assert_eq!(rc, NC_NOERR, "nc_put_att_double({name}) failed");
}

fn c_del_att(ncid: c_int, varid: c_int, name: &str) {
    let cn = cstr(name);
    // SAFETY: `ncid` is open and `cn` is NUL-terminated.
    let rc = unsafe { nc_del_att(ncid, varid, cn.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_del_att({name}) failed");
}

fn c_rename_att(ncid: c_int, varid: c_int, old_name: &str, new_name: &str) {
    let co = cstr(old_name);
    let cn = cstr(new_name);
    // SAFETY: `ncid` is open and both names are NUL-terminated.
    let rc = unsafe { nc_rename_att(ncid, varid, co.as_ptr(), cn.as_ptr()) };
    assert_eq!(rc, NC_NOERR, "nc_rename_att({old_name}->{new_name}) failed");
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        usize::from(self.next_u8().unwrap_or(0)) % bound
    }

    fn next_f64(&mut self) -> f64 {
        let raw = self.next_u8().unwrap_or(0);
        if raw == 255 {
            f64::NAN
        } else {
            (f64::from(raw) - 120.0) * 0.375
        }
    }
}

struct TempPair {
    rust_path: PathBuf,
    c_path: PathBuf,
}

impl TempPair {
    fn new() -> Self {
        let id = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::var_os("NETCDF_DIFF_FUZZ_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let pid = std::process::id();
        Self {
            rust_path: dir.join(format!("nc_stateful_rs_{pid}_{id}.nc")),
            c_path: dir.join(format!("nc_stateful_c_{pid}_{id}.nc")),
        }
    }
}

impl Drop for TempPair {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.rust_path);
        let _ = std::fs::remove_file(&self.c_path);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FuzzFormat {
    Classic,
    Offset64,
    Cdf5,
    Nc4,
    ArchivalNc4Classic,
}

impl FuzzFormat {
    fn from_byte(b: u8) -> Self {
        match b % 5 {
            0 => Self::Classic,
            1 => Self::Offset64,
            2 => Self::Cdf5,
            3 => Self::Nc4,
            _ => Self::ArchivalNc4Classic,
        }
    }

    fn is_nc4_family(self) -> bool {
        matches!(self, Self::Nc4 | Self::ArchivalNc4Classic)
    }

    fn supports_groups(self) -> bool {
        matches!(self, Self::Nc4)
    }

    fn rust_write_format(self) -> NcWriteFormat {
        match self {
            Self::Classic => NcWriteFormat::Classic,
            Self::Offset64 => NcWriteFormat::Offset64,
            Self::Cdf5 => NcWriteFormat::Cdf5,
            Self::Nc4 => NcWriteFormat::Nc4,
            Self::ArchivalNc4Classic => NcWriteFormat::Nc4Classic,
        }
    }

    fn c_cmode(self) -> c_int {
        match self {
            Self::Classic => NC_CLOBBER,
            Self::Offset64 => NC_CLOBBER | NC_64BIT_OFFSET,
            Self::Cdf5 => NC_CLOBBER | NC_64BIT_DATA,
            Self::Nc4 => NC_CLOBBER | NC_NETCDF4,
            Self::ArchivalNc4Classic => NC_CLOBBER | NC_NETCDF4 | NC_CLASSIC_MODEL,
        }
    }
}

#[derive(Debug, Clone)]
enum SnapshotAttr {
    Text(String),
    Doubles(Vec<f64>),
}

#[derive(Debug, Clone)]
struct SnapshotVar {
    shape: Vec<u64>,
    values: Vec<f64>,
    attrs: BTreeMap<String, SnapshotAttr>,
}

#[derive(Debug, Clone)]
struct SnapshotGroup {
    dims: BTreeMap<String, u64>,
    attrs: BTreeMap<String, SnapshotAttr>,
    vars: BTreeMap<String, SnapshotVar>,
    groups: BTreeMap<String, SnapshotGroup>,
}

fn assert_f64_parity(label: &str, lhs: &[f64], rhs: &[f64]) {
    assert_eq!(
        lhs.len(),
        rhs.len(),
        "differential length mismatch for {label}: {} vs {}",
        lhs.len(),
        rhs.len()
    );
    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        let ok = if a.is_nan() && b.is_nan() {
            true
        } else if a.is_nan() || b.is_nan() {
            false
        } else {
            (a - b).abs() <= 1e-12 + 1e-11 * b.abs()
        };
        assert!(
            ok,
            "differential value mismatch for {label}[{idx}]: lhs={a} vs rhs={b}"
        );
    }
}

fn assert_attr_parity(
    label: &str,
    lhs: &BTreeMap<String, SnapshotAttr>,
    rhs: &BTreeMap<String, SnapshotAttr>,
) {
    assert_eq!(
        lhs.keys().collect::<Vec<_>>(),
        rhs.keys().collect::<Vec<_>>(),
        "differential attribute keys mismatch for {label}"
    );
    for (k, lv) in lhs {
        let rv = &rhs[k];
        match (lv, rv) {
            (SnapshotAttr::Text(lt), SnapshotAttr::Text(rt)) => {
                assert_eq!(
                    lt.trim_end_matches('\0'),
                    rt.trim_end_matches('\0'),
                    "differential text attribute mismatch for {label}@{k}"
                );
            }
            (SnapshotAttr::Doubles(ld), SnapshotAttr::Doubles(rd)) => {
                assert_f64_parity(&format!("{label}@{k}"), ld, rd);
            }
            _ => panic!("differential attribute type mismatch for {label}@{k}"),
        }
    }
}

fn assert_group_parity(prefix: &str, lhs: &SnapshotGroup, rhs: &SnapshotGroup) {
    assert_eq!(lhs.dims, rhs.dims, "differential dims mismatch at {prefix}");
    assert_attr_parity(prefix, &lhs.attrs, &rhs.attrs);
    assert_eq!(
        lhs.vars.keys().collect::<Vec<_>>(),
        rhs.vars.keys().collect::<Vec<_>>(),
        "differential var names mismatch at {prefix}"
    );
    for (vname, lv) in &lhs.vars {
        let rv = &rhs.vars[vname];
        let vpath = format!("{prefix}/{vname}");
        assert_eq!(
            lv.shape, rv.shape,
            "differential shape mismatch for {vpath}"
        );
        assert_f64_parity(&vpath, &lv.values, &rv.values);
        assert_attr_parity(&vpath, &lv.attrs, &rv.attrs);
    }
    assert_eq!(
        lhs.groups.keys().collect::<Vec<_>>(),
        rhs.groups.keys().collect::<Vec<_>>(),
        "differential subgroups mismatch at {prefix}"
    );
    for (gname, lg) in &lhs.groups {
        assert_group_parity(&format!("{prefix}/{gname}"), lg, &rhs.groups[gname]);
    }
}

fn extract_rust_attrs(attrs: &[NcAttribute]) -> BTreeMap<String, SnapshotAttr> {
    let mut out = BTreeMap::new();
    for attr in attrs {
        if attr.name == "_FillValue" {
            continue;
        }
        if let Some(s) = attr.value.as_string() {
            out.insert(attr.name.clone(), SnapshotAttr::Text(s));
        } else if let Some(vals) = attr.value.as_f64_vec() {
            out.insert(attr.name.clone(), SnapshotAttr::Doubles(vals));
        }
    }
    out
}

fn snapshot_rust_group(nc: &NcFile, grp: &NcGroup, prefix: &str) -> SnapshotGroup {
    let dims = grp
        .dimensions
        .iter()
        .map(|d| (d.name.clone(), d.size))
        .collect();
    let attrs = extract_rust_attrs(&grp.attributes);
    let mut vars = BTreeMap::new();
    for var in &grp.variables {
        let full = if prefix.is_empty() {
            var.name.clone()
        } else {
            format!("{prefix}/{}", var.name)
        };
        let arr = nc
            .read_variable_as_f64(&full)
            .expect("netcdf-reader read_variable_as_f64 failed");
        vars.insert(
            var.name.clone(),
            SnapshotVar {
                shape: var.shape(),
                values: arr.into_raw_vec_and_offset().0,
                attrs: extract_rust_attrs(&var.attributes),
            },
        );
    }
    let mut groups = BTreeMap::new();
    for child in &grp.groups {
        let child_prefix = if prefix.is_empty() {
            child.name.clone()
        } else {
            format!("{prefix}/{}", child.name)
        };
        groups.insert(
            child.name.clone(),
            snapshot_rust_group(nc, child, &child_prefix),
        );
    }
    SnapshotGroup {
        dims,
        attrs,
        vars,
        groups,
    }
}

fn read_with_rust(path: &Path) -> SnapshotGroup {
    let opts = NcOpenOptions::default().with_security_limits(SecurityLimits::default());
    let nc = NcFile::open_with_options(path, opts).expect("netcdf-reader failed to open file");
    let root = nc.root_group().expect("netcdf-reader root_group failed");
    snapshot_rust_group(&nc, root, "")
}

fn read_c_attrs(ncid: c_int, varid: c_int, natts: c_int) -> BTreeMap<String, SnapshotAttr> {
    let mut out = BTreeMap::new();
    for idx in 0..natts {
        let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
        // SAFETY: `ncid` is open and `name_buf` holds `NC_MAX_NAME + 1` bytes.
        let rc = unsafe { nc_inq_attname(ncid, varid, idx, name_buf.as_mut_ptr()) };
        assert_eq!(rc, NC_NOERR);
        // SAFETY: `nc_inq_attname` NUL-terminates `name_buf` on `NC_NOERR`.
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if name == "_FillValue" {
            continue;
        }
        let cname = cstr(&name);
        let mut xtype: c_int = 0;
        let mut len: usize = 0;
        // SAFETY: valid open handle, NUL-terminated name, and output slots.
        let rc_att = unsafe { nc_inq_att(ncid, varid, cname.as_ptr(), &mut xtype, &mut len) };
        assert_eq!(rc_att, NC_NOERR);
        if xtype == NC_CHAR {
            let mut buf = vec![0u8; len];
            if len > 0 {
                // SAFETY: `buf` has exact byte capacity `len` reported by `nc_inq_att`.
                let rc_txt = unsafe {
                    nc_get_att_text(ncid, varid, cname.as_ptr(), buf.as_mut_ptr().cast())
                };
                assert_eq!(rc_txt, NC_NOERR);
            }
            let text = String::from_utf8_lossy(&buf).into_owned();
            out.insert(name, SnapshotAttr::Text(text));
        } else {
            let mut vals = vec![0.0_f64; len];
            if len > 0 {
                // SAFETY: `vals` has exact element capacity `len` reported by `nc_inq_att`.
                let rc_dbl =
                    unsafe { nc_get_att_double(ncid, varid, cname.as_ptr(), vals.as_mut_ptr()) };
                assert_eq!(rc_dbl, NC_NOERR);
            }
            out.insert(name, SnapshotAttr::Doubles(vals));
        }
    }
    out
}

fn snapshot_c_group(ncid: c_int) -> SnapshotGroup {
    let mut ndims: c_int = 0;
    let mut nvars: c_int = 0;
    let mut natts: c_int = 0;
    // SAFETY: `ncid` is an open libnetcdf group/file handle.
    let rc_d = unsafe { nc_inq_ndims(ncid, &mut ndims) };
    assert_eq!(rc_d, NC_NOERR);
    // SAFETY: `ncid` is an open libnetcdf group/file handle.
    let rc_v = unsafe { nc_inq_nvars(ncid, &mut nvars) };
    assert_eq!(rc_v, NC_NOERR);
    // SAFETY: `ncid` is an open libnetcdf group/file handle.
    let rc_a = unsafe { nc_inq_natts(ncid, &mut natts) };
    assert_eq!(rc_a, NC_NOERR);

    let mut dims = BTreeMap::new();
    for dimid in 0..ndims {
        let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
        let mut len: usize = 0;
        // SAFETY: `ncid` is open and `name_buf` holds `NC_MAX_NAME + 1` bytes.
        let rc_dim = unsafe { nc_inq_dim(ncid, dimid, name_buf.as_mut_ptr(), &mut len) };
        if rc_dim == NC_NOERR {
            // SAFETY: libnetcdf NUL-terminates `name_buf` on `NC_NOERR`.
            let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            dims.insert(name, len as u64);
        }
    }

    let attrs = read_c_attrs(ncid, NC_GLOBAL, natts);

    let mut vars = BTreeMap::new();
    for varid in 0..nvars {
        let mut name_buf = [0 as c_char; NC_MAX_NAME + 1];
        // SAFETY: `ncid` is open and `name_buf` holds `NC_MAX_NAME + 1` bytes.
        let rc_vn = unsafe { nc_inq_varname(ncid, varid, name_buf.as_mut_ptr()) };
        assert_eq!(rc_vn, NC_NOERR);
        // SAFETY: libnetcdf NUL-terminates `name_buf` on `NC_NOERR`.
        let vname = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut vndims: c_int = 0;
        let mut vnatts: c_int = 0;
        // SAFETY: valid open handle and output pointers.
        let rc_nd = unsafe { nc_inq_varndims(ncid, varid, &mut vndims) };
        assert_eq!(rc_nd, NC_NOERR);
        // SAFETY: valid open handle and output pointers.
        let rc_na = unsafe { nc_inq_varnatts(ncid, varid, &mut vnatts) };
        assert_eq!(rc_na, NC_NOERR);
        let rank = vndims.max(0) as usize;
        let mut dimids = vec![0 as c_int; rank];
        if rank > 0 {
            // SAFETY: `dimids` has capacity `rank`.
            let rc_di = unsafe { nc_inq_vardimid(ncid, varid, dimids.as_mut_ptr()) };
            assert_eq!(rc_di, NC_NOERR);
        }
        let mut shape = Vec::with_capacity(rank);
        let mut elems: usize = 1;
        for did in dimids {
            let mut dlen: usize = 0;
            // SAFETY: valid open handle and dimid.
            let rc_dl = unsafe { nc_inq_dimlen(ncid, did, &mut dlen) };
            assert_eq!(rc_dl, NC_NOERR);
            shape.push(dlen as u64);
            elems = elems.saturating_mul(dlen);
        }
        let mut values = vec![0.0_f64; elems];
        if elems > 0 {
            // SAFETY: `values` is sized to `elems` doubles for this variable.
            let rc_gv = unsafe { nc_get_var_double(ncid, varid, values.as_mut_ptr()) };
            assert_eq!(rc_gv, NC_NOERR);
        }
        let vattrs = read_c_attrs(ncid, varid, vnatts);
        vars.insert(
            vname,
            SnapshotVar {
                shape,
                values,
                attrs: vattrs,
            },
        );
    }

    let mut groups = BTreeMap::new();
    let mut numgrps: c_int = 0;
    // SAFETY: `nc_inq_grps` accepts a null `ncids` pointer to query group count.
    let rc_ng = unsafe { nc_inq_grps(ncid, &mut numgrps, std::ptr::null_mut()) };
    if rc_ng == NC_NOERR && numgrps > 0 {
        let mut gids = vec![0 as c_int; numgrps as usize];
        // SAFETY: `gids` holds `numgrps` slots.
        let rc_gl = unsafe { nc_inq_grps(ncid, &mut numgrps, gids.as_mut_ptr()) };
        assert_eq!(rc_gl, NC_NOERR);
        for gid in gids {
            let mut gname_buf = [0 as c_char; NC_MAX_NAME + 1];
            // SAFETY: `gid` is a valid child group handle and `gname_buf` holds `NC_MAX_NAME + 1` bytes.
            let rc_gn = unsafe { nc_inq_grpname(gid, gname_buf.as_mut_ptr()) };
            assert_eq!(rc_gn, NC_NOERR);
            // SAFETY: libnetcdf NUL-terminates `gname_buf` on `NC_NOERR`.
            let gname = unsafe { CStr::from_ptr(gname_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            groups.insert(gname, snapshot_c_group(gid));
        }
    }

    SnapshotGroup {
        dims,
        attrs,
        vars,
        groups,
    }
}

fn read_with_c(path: &Path) -> SnapshotGroup {
    let ncid = c_open(path, NC_NOWRITE);
    let snap = snapshot_c_group(ncid);
    c_close(ncid);
    snap
}

fn verify_checkpoint(pair: &TempPair, fmt: FuzzFormat) {
    if fmt == FuzzFormat::ArchivalNc4Classic {
        let profile = NcArchivalProfile::archival_nc4_classic();
        verify_hdf5_path(&pair.rust_path, Some(&profile.hdf5))
            .expect("archival_nc4_classic verify_hdf5_path failed");
    }
    let rr = read_with_rust(&pair.rust_path);
    let rc = read_with_c(&pair.rust_path);
    let cr = read_with_rust(&pair.c_path);
    let cc = read_with_c(&pair.c_path);

    assert_group_parity("rust_file(rust_vs_c)", &rr, &rc);
    assert_group_parity("c_file(rust_vs_c)", &cr, &cc);
    assert_group_parity("rust_vs_c_writers", &rr, &cc);
}

fn run_stateful_sequence(data: &[u8]) {
    if data.len() < 8 || data.len() > MAX_INPUT_BYTES {
        return;
    }
    let mut cur = ByteCursor::new(data);
    let fmt = FuzzFormat::from_byte(cur.next_u8().unwrap_or(0));
    let nx = 2 + (cur.next_usize((MAX_DIM_LEN - 1) as usize) as u64);
    let init_t = 1 + (cur.next_usize(4) as u64);
    let use_deflate = fmt.is_nc4_family() && (cur.next_u8().unwrap_or(0) & 1) != 0;
    let use_fletcher = fmt.is_nc4_family() && (cur.next_u8().unwrap_or(0) & 1) != 0;
    let steps = 1 + cur.next_usize(MAX_STEPS);

    let pair = TempPair::new();

    let mut t_len = init_t;
    let mut x_dim_name = String::from("x");
    let mut main_var_name = String::from("tas");
    let mut root_attrs: BTreeSet<String> = BTreeSet::new();
    let mut var_attrs: BTreeSet<String> = BTreeSet::new();
    let mut extra_vars: Vec<(String, bool)> = Vec::new();
    let mut groups: Vec<String> = Vec::new();

    let init_vals: Vec<f64> = (0..(t_len * nx) as usize).map(|_| cur.next_f64()).collect();
    let fixed_vals: Vec<f64> = (0..nx as usize).map(|_| cur.next_f64()).collect();
    let chunk_t = t_len.clamp(1, 2);
    let chunk_x = nx.clamp(1, 4);

    // 1. Initial creation in netcdf-rust.
    {
        let mut b = NcFileBuilder::new();
        if fmt == FuzzFormat::ArchivalNc4Classic {
            b.set_archival_profile(Some(NcArchivalProfile::archival_nc4_classic()));
        } else if !fmt.is_nc4_family() {
            b.set_layout_hints(LayoutHints::default().header_min_free(4096));
        }
        let td = b.add_unlimited_dimension("time").expect("add time dim");
        let xd = b.add_dimension(&x_dim_name, nx).expect("add x dim");
        let v_main = b
            .add_variable::<f64>(&main_var_name, &[td, xd])
            .expect("add main var");
        let v_fix = b.add_variable::<f64>("lon", &[xd]).expect("add fixed var");
        if fmt.is_nc4_family() {
            b.set_variable_chunking(v_main, [chunk_t, chunk_x])
                .expect("chunking");
            if use_deflate {
                b.set_variable_deflate(v_main, Some(3), true)
                    .expect("deflate");
            }
            if use_fletcher {
                b.set_variable_fletcher32(v_main, true).expect("fletcher32");
            }
        }
        b.write_variable(v_main, &init_vals).expect("write main");
        b.write_variable(v_fix, &fixed_vals).expect("write fixed");
        b.add_attribute("title", NcAttrValue::Chars("stateful_diff".into()))
            .expect("add title");
        b.add_variable_attribute(v_main, "units", NcAttrValue::Chars("K".into()))
            .expect("add units");
        root_attrs.insert("title".into());
        var_attrs.insert("units".into());

        b.write_path(
            &pair.rust_path,
            NcWriteOptions {
                format: fmt.rust_write_format(),
            },
            true,
        )
        .expect("rust initial write_path failed");
    }

    // 2. Identical initial creation in libnetcdf.
    {
        let ncid = c_create(&pair.c_path, fmt.c_cmode());
        let td_id = c_def_dim(ncid, "time", NC_UNLIMITED);
        let xd_id = c_def_dim(ncid, &x_dim_name, nx as usize);
        let v_main_id = c_def_var(ncid, &main_var_name, NC_DOUBLE, &[td_id, xd_id]);
        let v_fix_id = c_def_var(ncid, "lon", NC_DOUBLE, &[xd_id]);
        if fmt.is_nc4_family() {
            c_def_chunking(ncid, v_main_id, Some(&[chunk_t as usize, chunk_x as usize]));
            if use_deflate {
                c_def_deflate(ncid, v_main_id, true, 3);
            }
            if use_fletcher {
                c_def_fletcher32(ncid, v_main_id);
            }
        }
        c_put_text_attr(ncid, NC_GLOBAL, "title", "stateful_diff");
        c_put_text_attr(ncid, v_main_id, "units", "K");
        c_enddef(ncid);
        c_put_vara_f64(
            ncid,
            v_main_id,
            &[0, 0],
            &[t_len as usize, nx as usize],
            &init_vals,
        );
        c_put_var_f64(ncid, v_fix_id, &fixed_vals);
        c_close(ncid);
    }

    verify_checkpoint(&pair, fmt);

    // 3. Stateful mutation loop across reopen sessions.
    let mut attr_seq: u32 = 0;
    let mut var_seq: u32 = 0;
    let mut grp_seq: u32 = 0;
    let mut renamed_var = false;
    let mut renamed_dim = false;

    for step in 0..steps {
        let Some(op_raw) = cur.next_u8() else {
            break;
        };
        let op = op_raw % 8;

        if fmt.is_nc4_family() {
            let mut app = if fmt == FuzzFormat::ArchivalNc4Classic {
                Nc4Appender::open_path_with_profile(
                    &pair.rust_path,
                    NcArchivalProfile::archival_nc4_classic(),
                )
                .expect("rust archival appender open")
            } else {
                Nc4Appender::open_path(&pair.rust_path).expect("rust nc4 appender open")
            };
            let ncid = c_open(&pair.c_path, NC_WRITE);

            match op {
                0 if t_len < 16 => {
                    let add = 1 + (cur.next_usize(3) as u64);
                    let main_vals: Vec<f64> = (0..(add * nx)).map(|_| cur.next_f64()).collect();
                    let main_bytes: Vec<u8> =
                        main_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let mut extra_payloads: Vec<(String, Vec<f64>, Vec<u8>)> = Vec::new();
                    for (ev_name, has_time) in &extra_vars {
                        if *has_time {
                            let vals: Vec<f64> = (0..(add * nx)).map(|_| cur.next_f64()).collect();
                            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                            extra_payloads.push((ev_name.clone(), vals, raw));
                        }
                    }
                    let mut slices = vec![AppendVarSlice::from_le_bytes(
                        &main_var_name,
                        NcType::Double,
                        &main_bytes,
                    )];
                    for (ev_name, _, raw) in &extra_payloads {
                        slices.push(AppendVarSlice::from_le_bytes(ev_name, NcType::Double, raw));
                    }
                    app.append_along_dim("time", add, &slices)
                        .expect("rust append_along_dim");

                    let vid = c_inq_varid(ncid, &main_var_name);
                    c_put_vara_f64(
                        ncid,
                        vid,
                        &[t_len as usize, 0],
                        &[add as usize, nx as usize],
                        &main_vals,
                    );
                    for (ev_name, vals, _) in &extra_payloads {
                        let evid = c_inq_varid(ncid, ev_name);
                        c_put_vara_f64(
                            ncid,
                            evid,
                            &[t_len as usize, 0],
                            &[add as usize, nx as usize],
                            vals,
                        );
                    }
                    t_len += add;
                }
                1 if t_len > 0 => {
                    let t0 = cur.next_usize(t_len as usize) as u64;
                    let x0 = cur.next_usize(nx as usize) as u64;
                    let strided = (cur.next_u8().unwrap_or(0) & 1) != 0 && nx >= 3;
                    let vid = c_inq_varid(ncid, &main_var_name);
                    if strided {
                        let count_x = (nx - x0).div_ceil(2);
                        let mut vals = Vec::with_capacity(count_x as usize);
                        for k in 0..count_x {
                            let v = cur.next_f64();
                            vals.push(v);
                            app.write_region(&main_var_name, &[t0, x0 + k * 2], &[1, 1], &[v])
                                .expect("rust strided write_region");
                        }
                        c_put_vars_f64(
                            ncid,
                            vid,
                            &[t0 as usize, x0 as usize],
                            &[1, count_x as usize],
                            &[1, 2],
                            &vals,
                        );
                    } else {
                        let ct = (1 + cur.next_usize((t_len - t0) as usize) as u64).min(3);
                        let cx = (1 + cur.next_usize((nx - x0) as usize) as u64).min(4);
                        let vals: Vec<f64> = (0..(ct * cx)).map(|_| cur.next_f64()).collect();
                        app.write_region(&main_var_name, &[t0, x0], &[ct, cx], &vals)
                            .expect("rust partial write_region");
                        c_put_vara_f64(
                            ncid,
                            vid,
                            &[t0 as usize, x0 as usize],
                            &[ct as usize, cx as usize],
                            &vals,
                        );
                    }
                }
                2 => {
                    let burst = if cur.next_usize(3) == 0 {
                        10usize
                    } else {
                        2usize
                    };
                    let on_var = (cur.next_u8().unwrap_or(0) & 1) != 0;
                    let target_vid = if on_var {
                        c_inq_varid(ncid, &main_var_name)
                    } else {
                        NC_GLOBAL
                    };
                    c_redef(ncid);
                    for j in 0..burst {
                        attr_seq += 1;
                        let aname = format!("a_{attr_seq:03}");
                        let large = j == 0 && (step % 2 == 0);
                        let text = if large {
                            format!("ochk_payload_{attr_seq}_").repeat(32)
                        } else {
                            format!("val_{attr_seq}")
                        };
                        app.set_attribute(
                            on_var.then_some(main_var_name.as_str()),
                            &NcAttribute {
                                name: aname.clone(),
                                value: NcAttrValue::Chars(text.clone()),
                            },
                        )
                        .expect("rust set_attribute");
                        c_put_text_attr(ncid, target_vid, &aname, &text);
                        if on_var {
                            var_attrs.insert(aname);
                        } else {
                            root_attrs.insert(aname);
                        }
                    }
                    c_enddef(ncid);
                }
                3 => {
                    if let Some(victim) = root_attrs.iter().next().cloned() {
                        app.delete_attribute(None, &victim)
                            .expect("rust delete_attribute");
                        c_redef(ncid);
                        c_del_att(ncid, NC_GLOBAL, &victim);
                        c_enddef(ncid);
                        root_attrs.remove(&victim);
                    }
                }
                4 => {
                    let sub = cur.next_usize(3);
                    if sub == 0 && !renamed_var {
                        let new_name = "tas_renamed";
                        app.rename_variable(&main_var_name, new_name)
                            .expect("rust rename_variable");
                        c_redef(ncid);
                        let vid = c_inq_varid(ncid, &main_var_name);
                        c_rename_var(ncid, vid, new_name);
                        c_enddef(ncid);
                        main_var_name = new_name.to_string();
                        renamed_var = true;
                    } else if sub == 1 && !renamed_dim {
                        let new_dim = "x_renamed";
                        app.rename_dimension(&x_dim_name, new_dim)
                            .expect("rust rename_dimension");
                        c_redef(ncid);
                        let did = c_inq_dimid(ncid, &x_dim_name);
                        c_rename_dim(ncid, did, new_dim);
                        c_enddef(ncid);
                        x_dim_name = new_dim.to_string();
                        renamed_dim = true;
                    } else if let Some(old_attr) = root_attrs.iter().next().cloned() {
                        attr_seq += 1;
                        let new_attr = format!("ra_{attr_seq:03}");
                        app.rename_attribute(None, &old_attr, &new_attr)
                            .expect("rust rename_attribute");
                        c_redef(ncid);
                        c_rename_att(ncid, NC_GLOBAL, &old_attr, &new_attr);
                        c_enddef(ncid);
                        root_attrs.remove(&old_attr);
                        root_attrs.insert(new_attr);
                    }
                }
                5 if fmt.supports_groups() && groups.len() < 4 => {
                    grp_seq += 1;
                    let gname = format!("g{grp_seq}");
                    let subname = format!("sub{grp_seq}");
                    let full = format!("{gname}/{subname}");
                    let gvals = vec![cur.next_f64(), f64::from(grp_seq)];
                    app.create_group(&full).expect("rust create_group");
                    app.set_attribute(
                        Some(&full),
                        &NcAttribute {
                            name: "gmeta".into(),
                            value: NcAttrValue::Doubles(gvals.clone()),
                        },
                    )
                    .expect("rust group attr");

                    let gid = c_def_grp(ncid, &gname);
                    let sub_gid = c_def_grp(gid, &subname);
                    c_put_f64_attr(sub_gid, NC_GLOBAL, "gmeta", &gvals);
                    groups.push(full);
                }
                6 if extra_vars.len() < 3 => {
                    var_seq += 1;
                    let vname = format!("extra_{var_seq}");
                    let has_time = (cur.next_u8().unwrap_or(0) & 1) != 0;
                    let flt_mode = cur.next_usize(3);
                    let td_id = c_inq_dimid(ncid, "time");
                    let xd_id = c_inq_dimid(ncid, &x_dim_name);

                    if has_time {
                        let vals: Vec<f64> = (0..(t_len * nx)).map(|_| cur.next_f64()).collect();
                        let ct_chunk = t_len.clamp(1, 3);
                        let cx_chunk = nx.clamp(1, 3);
                        let mut spec = AppendVariableSpec::new::<f64>(
                            &vname,
                            vec!["time".into(), x_dim_name.clone()],
                        )
                        .chunked(vec![ct_chunk, cx_chunk]);
                        if flt_mode >= 1 {
                            spec = spec.deflate(2, true);
                        }
                        if flt_mode == 2 {
                            spec = spec.fletcher32(true);
                        }
                        app.add_variable(&spec, &vals).expect("rust add_variable");

                        c_redef(ncid);
                        let vid = c_def_var(ncid, &vname, NC_DOUBLE, &[td_id, xd_id]);
                        c_def_chunking(ncid, vid, Some(&[ct_chunk as usize, cx_chunk as usize]));
                        if flt_mode >= 1 {
                            c_def_deflate(ncid, vid, true, 2);
                        }
                        if flt_mode == 2 {
                            c_def_fletcher32(ncid, vid);
                        }
                        c_enddef(ncid);
                        c_put_vara_f64(ncid, vid, &[0, 0], &[t_len as usize, nx as usize], &vals);
                    } else {
                        let vals: Vec<f64> = (0..nx).map(|_| cur.next_f64()).collect();
                        let spec = AppendVariableSpec::new::<f64>(&vname, vec![x_dim_name.clone()]);
                        app.add_variable(&spec, &vals)
                            .expect("rust add_variable 1d");

                        c_redef(ncid);
                        let vid = c_def_var(ncid, &vname, NC_DOUBLE, &[xd_id]);
                        c_def_chunking(ncid, vid, None);
                        c_enddef(ncid);
                        c_put_var_f64(ncid, vid, &vals);
                    }
                    extra_vars.push((vname, has_time));
                }
                _ => {
                    attr_seq += 1;
                    let aname = format!("num_{attr_seq:03}");
                    let vals = vec![cur.next_f64(), cur.next_f64()];
                    app.set_attribute(
                        None,
                        &NcAttribute {
                            name: aname.clone(),
                            value: NcAttrValue::Doubles(vals.clone()),
                        },
                    )
                    .expect("rust num attr");
                    c_redef(ncid);
                    c_put_f64_attr(ncid, NC_GLOBAL, &aname, &vals);
                    c_enddef(ncid);
                    root_attrs.insert(aname);
                }
            }

            if fmt == FuzzFormat::ArchivalNc4Classic {
                let _ = app
                    .finish_verified()
                    .expect("rust archival finish_verified");
            } else {
                let _ = app.finish().expect("rust nc4 finish");
            }
            c_close(ncid);
        } else {
            let mut ed =
                ClassicFileEditor::open_path(&pair.rust_path).expect("rust classic editor open");
            let ncid = c_open(&pair.c_path, NC_WRITE);

            match op % 4 {
                0 if t_len < 16 => {
                    let add = 1 + (cur.next_usize(3) as u64);
                    let vals: Vec<f64> = (0..(add * nx)).map(|_| cur.next_f64()).collect();
                    let be_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
                    let slices = [ClassicRecordSlice::from_be_bytes(
                        &main_var_name,
                        NcType::Double,
                        &be_bytes,
                    )];
                    ed.append_records(add, &slices)
                        .expect("rust classic append_records");

                    let vid = c_inq_varid(ncid, &main_var_name);
                    c_put_vara_f64(
                        ncid,
                        vid,
                        &[t_len as usize, 0],
                        &[add as usize, nx as usize],
                        &vals,
                    );
                    t_len += add;
                }
                1 => {
                    attr_seq += 1;
                    let aname = format!("ca_{attr_seq:03}");
                    let text = format!("classic_payload_{attr_seq}_").repeat(16);
                    ed.redef().expect("rust redef");
                    ed.set_attribute(
                        None,
                        NcAttribute {
                            name: aname.clone(),
                            value: NcAttrValue::Chars(text.clone()),
                        },
                    )
                    .expect("rust classic set_attribute");
                    ed.enddef(ClassicEnddefParams::default())
                        .expect("rust enddef");

                    c_redef(ncid);
                    c_put_text_attr(ncid, NC_GLOBAL, &aname, &text);
                    c_enddef(ncid);
                    root_attrs.insert(aname);
                }
                2 => {
                    if let Some(victim) = root_attrs.iter().next().cloned() {
                        ed.redef().expect("rust redef");
                        ed.delete_attribute(None, &victim)
                            .expect("rust classic delete_attribute");
                        ed.enddef(ClassicEnddefParams::default())
                            .expect("rust enddef");

                        c_redef(ncid);
                        c_del_att(ncid, NC_GLOBAL, &victim);
                        c_enddef(ncid);
                        root_attrs.remove(&victim);
                    }
                }
                _ => {
                    if !renamed_var {
                        let new_name = "tas_classic";
                        ed.redef().expect("rust redef");
                        ed.rename_variable(&main_var_name, new_name)
                            .expect("rust classic rename_variable");
                        ed.enddef(ClassicEnddefParams::default())
                            .expect("rust enddef");

                        c_redef(ncid);
                        let vid = c_inq_varid(ncid, &main_var_name);
                        c_rename_var(ncid, vid, new_name);
                        c_enddef(ncid);
                        main_var_name = new_name.to_string();
                        renamed_var = true;
                    }
                }
            }

            let _ = ed.finish().expect("rust classic finish");
            c_close(ncid);
        }

        verify_checkpoint(&pair, fmt);
    }
}

fuzz_target!(|data: &[u8]| {
    run_stateful_sequence(data);
});
