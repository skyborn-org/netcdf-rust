//! Parallel directory and glob NetCDF header scanner for persistent metadata catalogs.
//!
//! Extracts per-file format, `(mtime_ns, size)`, group hierarchy, dimensions, variable
//! schemas, configurable global attributes, CF time range (reading only coordinate endpoints),
//! and spatial bounding box without loading variable data arrays.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use netcdf_core::{NcAttrValue, NcGroup, NcType};
#[cfg(feature = "cf")]
use netcdf_core::{NcSliceInfo, NcSliceInfoElem};

use crate::error::{Error, Result};
use crate::{NcFile, NcMetadataMode, NcOpenOptions};

/// Default CMIP/CF global attributes collected when `CatalogOptions::attr_keys` is `None`.
pub const DEFAULT_CATALOG_ATTRS: &[&str] = &[
    "source_id",
    "experiment_id",
    "member_id",
    "variant_label",
    "table_id",
    "variable_id",
    "grid_label",
    "institution_id",
    "activity_id",
    "Conventions",
    "title",
];

const NETCDF_FILE_EXTS: &[&str] = &[".nc", ".nc4", ".cdf"];
#[cfg(feature = "cf")]
const MAX_COORD_BBOX_ELEMENTS: u64 = 1_000_000;

/// Dimension metadata recorded by [`scan_catalog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogDimension {
    pub group_path: String,
    pub name: String,
    pub size: u64,
    pub is_unlimited: bool,
}

/// Variable schema metadata recorded by [`scan_catalog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogVariable {
    pub group_path: String,
    pub name: String,
    pub dimensions: Vec<String>,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub chunk_shape: Option<Vec<u64>>,
    pub standard_name: Option<String>,
    pub units: Option<String>,
    pub long_name: Option<String>,
}

/// Metadata summary extracted from a single NetCDF dataset file.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogFileRecord {
    pub path: String,
    pub mtime_ns: i64,
    pub size: u64,
    pub format: String,
    pub groups: Vec<String>,
    pub dimensions: Vec<CatalogDimension>,
    pub variables: Vec<CatalogVariable>,
    pub global_attrs: Vec<(String, String)>,
    pub time_var: Option<String>,
    pub time_units: Option<String>,
    pub time_calendar: Option<String>,
    pub time_start: Option<String>,
    pub time_end: Option<String>,
    pub time_start_num: Option<f64>,
    pub time_end_num: Option<f64>,
    pub lat_min: Option<f64>,
    pub lat_max: Option<f64>,
    pub lon_min: Option<f64>,
    pub lon_max: Option<f64>,
}

/// Non-fatal scan error reported when `CatalogOptions::ignore_errors` is `true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogScanError {
    pub path: String,
    pub message: String,
}

/// Result returned by [`scan_catalog`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CatalogScanResult {
    pub records: Vec<CatalogFileRecord>,
    pub skipped: usize,
    pub seen_paths: Vec<String>,
    pub errors: Vec<CatalogScanError>,
}

/// Options controlling [`scan_catalog`] discovery and header extraction.
#[derive(Debug, Clone)]
pub struct CatalogOptions {
    /// Recurse into subdirectories when scanning directory inputs.
    pub recursive: bool,
    /// Include recognized compressed/archive containers during discovery.
    pub include_archives: bool,
    /// Global attributes to capture (`None` uses [`DEFAULT_CATALOG_ATTRS`]; `["*"]` captures all).
    pub attr_keys: Option<Vec<String>>,
    /// Worker thread count (`None` uses Rayon default pool).
    pub num_threads: Option<usize>,
    /// Collect per-file errors instead of aborting the scan on the first failure.
    pub ignore_errors: bool,
    /// Existing `(mtime_ns, size)` index entries whose files can be skipped without reopening.
    pub skip_unchanged: HashMap<String, (i64, u64)>,
    /// Optional per-member byte limit for compressed/archive containers.
    pub max_archive_bytes: Option<usize>,
}

impl Default for CatalogOptions {
    fn default() -> Self {
        Self {
            recursive: true,
            include_archives: true,
            attr_keys: None,
            num_threads: None,
            ignore_errors: false,
            skip_unchanged: HashMap::new(),
            max_archive_bytes: None,
        }
    }
}

fn dtype_label(dtype: &NcType) -> String {
    match dtype {
        NcType::Byte => "i1".into(),
        NcType::UByte => "u1".into(),
        NcType::Char => "S1".into(),
        NcType::Short => "i2".into(),
        NcType::UShort => "u2".into(),
        NcType::Int => "i4".into(),
        NcType::UInt => "u4".into(),
        NcType::Int64 => "i8".into(),
        NcType::UInt64 => "u8".into(),
        NcType::Float => "f4".into(),
        NcType::Double => "f8".into(),
        NcType::String => "str".into(),
        NcType::Enum { .. } => "enum".into(),
        NcType::VLen { .. } => "vlen".into(),
        NcType::Compound { .. } => "compound".into(),
        NcType::Opaque { tag, .. } => {
            if tag.is_empty() {
                "opaque".into()
            } else {
                format!("opaque:{tag}")
            }
        }
        NcType::Array { .. } => "array".into(),
    }
}

fn format_slice<T: std::fmt::Display>(vals: &[T]) -> String {
    let mut out = String::new();
    for (idx, val) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&val.to_string());
    }
    out
}

fn attr_value_to_string(val: &NcAttrValue) -> Option<String> {
    match val {
        NcAttrValue::Chars(s) => Some(s.clone()),
        NcAttrValue::Strings(v) if v.len() == 1 => Some(v[0].clone()),
        NcAttrValue::Strings(v) => Some(v.join(",")),
        NcAttrValue::Bytes(v) => Some(format_slice(v)),
        NcAttrValue::UBytes(v) => Some(format_slice(v)),
        NcAttrValue::Shorts(v) => Some(format_slice(v)),
        NcAttrValue::UShorts(v) => Some(format_slice(v)),
        NcAttrValue::Ints(v) => Some(format_slice(v)),
        NcAttrValue::UInts(v) => Some(format_slice(v)),
        NcAttrValue::Int64s(v) => Some(format_slice(v)),
        NcAttrValue::UInt64s(v) => Some(format_slice(v)),
        NcAttrValue::Floats(v) => Some(format_slice(v)),
        NcAttrValue::Doubles(v) => Some(format_slice(v)),
        NcAttrValue::UserDefined { .. } => None,
    }
}

fn system_time_to_ns(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => {
            let neg = i128::try_from(err.duration().as_nanos()).unwrap_or(i128::MAX);
            i64::try_from(-neg).unwrap_or(i64::MIN)
        }
    }
}

fn has_glob_meta(text: &str) -> bool {
    text.bytes().any(|b| matches!(b, b'*' | b'?' | b'['))
}

fn is_candidate_file(path: &Path, include_archives: bool) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if NETCDF_FILE_EXTS.iter().any(|ext| lower.ends_with(ext)) {
        return true;
    }
    #[cfg(feature = "archive")]
    if include_archives {
        return crate::archive::is_archive_extension(&lower);
    }
    let _ = include_archives;
    false
}

fn collect_dir_files(
    dir: &Path,
    recursive: bool,
    include_archives: bool,
    out: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let entries = match fs::read_dir(io_guard::normalize_open_path(dir)) {
        Ok(it) => it,
        Err(err) => return Err(Error::Io(err)),
    };
    for entry_res in entries {
        let entry = entry_res?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() && !file_type.is_symlink() {
            if recursive {
                collect_dir_files(&path, true, include_archives, out)?;
            }
        } else if (file_type.is_file() || file_type.is_symlink())
            && is_candidate_file(&path, include_archives)
        {
            out.insert(path);
        }
    }
    Ok(())
}

fn expand_glob_pattern(
    pattern: &str,
    include_archives: bool,
    out: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let raw_path = Path::new(pattern);
    let mut base = PathBuf::new();
    let mut segs: Vec<String> = Vec::new();
    let mut saw_glob = false;

    for comp in raw_path.components() {
        match comp {
            Component::Prefix(p) => base.push(p.as_os_str()),
            Component::RootDir => base.push(comp.as_os_str()),
            Component::CurDir if !saw_glob => base.push("."),
            Component::ParentDir if !saw_glob => base.push(".."),
            other => {
                let s = other.as_os_str().to_string_lossy().into_owned();
                if !saw_glob && !has_glob_meta(&s) {
                    base.push(&s);
                } else {
                    saw_glob = true;
                    segs.push(s);
                }
            }
        }
    }
    if base.as_os_str().is_empty() {
        base.push(".");
    }
    if segs.is_empty() {
        if base.is_file() && is_candidate_file(&base, include_archives) {
            out.insert(base);
        }
        return Ok(());
    }
    walk_glob(&base, &segs, include_archives, out)
}

fn walk_glob(
    dir: &Path,
    segs: &[String],
    include_archives: bool,
    out: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let Some((head, tail)) = segs.split_first() else {
        if dir.is_file() && is_candidate_file(dir, include_archives) {
            out.insert(dir.to_path_buf());
        }
        return Ok(());
    };
    if head == "**" {
        walk_glob(dir, tail, include_archives, out)?;
        if let Ok(entries) = fs::read_dir(io_guard::normalize_open_path(dir)) {
            for entry in entries.flatten() {
                let path = entry.path();
                if entry
                    .file_type()
                    .is_ok_and(|ft| ft.is_dir() && !ft.is_symlink())
                {
                    walk_glob(&path, segs, include_archives, out)?;
                }
            }
        }
        return Ok(());
    }
    let Ok(entries) = fs::read_dir(io_guard::normalize_open_path(dir)) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !crate::diff::schema::glob_match(head, name_str) {
            continue;
        }
        let path = entry.path();
        if tail.is_empty() {
            if entry
                .file_type()
                .is_ok_and(|ft| ft.is_file() || ft.is_symlink())
                && is_candidate_file(&path, include_archives)
            {
                out.insert(path);
            }
        } else if entry
            .file_type()
            .is_ok_and(|ft| ft.is_dir() && !ft.is_symlink())
        {
            walk_glob(&path, tail, include_archives, out)?;
        }
    }
    Ok(())
}

/// Expand files, directories, and glob patterns into a sorted, deduplicated file list.
pub fn expand_catalog_paths(
    inputs: &[PathBuf],
    recursive: bool,
    include_archives: bool,
) -> Result<Vec<PathBuf>> {
    let mut found = BTreeSet::new();
    for input in inputs {
        let text = input.to_string_lossy();
        if has_glob_meta(&text) {
            expand_glob_pattern(&text, include_archives, &mut found)?;
        } else if input.is_dir() {
            collect_dir_files(input, recursive, include_archives, &mut found)?;
        } else {
            found.insert(input.clone());
        }
    }
    Ok(found.into_iter().collect())
}

fn collect_group_tree(
    group: &NcGroup,
    group_path: &str,
    groups: &mut Vec<String>,
    dimensions: &mut Vec<CatalogDimension>,
    variables: &mut Vec<CatalogVariable>,
) {
    groups.push(group_path.to_string());
    for dim in &group.dimensions {
        dimensions.push(CatalogDimension {
            group_path: group_path.to_string(),
            name: dim.name.clone(),
            size: dim.size,
            is_unlimited: dim.is_unlimited,
        });
    }
    for var in &group.variables {
        let standard_name = var
            .attribute("standard_name")
            .and_then(|a| a.value.as_string());
        let units = var.attribute("units").and_then(|a| a.value.as_string());
        let long_name = var.attribute("long_name").and_then(|a| a.value.as_string());
        variables.push(CatalogVariable {
            group_path: group_path.to_string(),
            name: var.name.clone(),
            dimensions: var.dimensions.iter().map(|d| d.name.clone()).collect(),
            dtype: dtype_label(&var.dtype),
            shape: var.shape(),
            chunk_shape: var.chunk_shape().map(<[u64]>::to_vec),
            standard_name,
            units,
            long_name,
        });
    }
    for child in &group.groups {
        let child_path = if group_path == "/" {
            format!("/{}", child.name)
        } else {
            format!("{group_path}/{}", child.name)
        };
        collect_group_tree(child, &child_path, groups, dimensions, variables);
    }
}

fn collect_global_attrs(root: &NcGroup, attr_keys: Option<&[String]>) -> Vec<(String, String)> {
    let capture_all = attr_keys.is_some_and(|keys| keys.iter().any(|k| k == "*"));
    let allowed: Option<Vec<&str>> = if capture_all {
        None
    } else if let Some(keys) = attr_keys {
        Some(keys.iter().map(String::as_str).collect())
    } else {
        Some(DEFAULT_CATALOG_ATTRS.to_vec())
    };
    let mut out = Vec::new();
    for attr in &root.attributes {
        if let Some(ref list) = allowed {
            if !list.iter().any(|&k| k == attr.name) {
                continue;
            }
        }
        if let Some(val) = attr_value_to_string(&attr.value) {
            out.push((attr.name.clone(), val));
        }
    }
    out
}

#[cfg(feature = "cf")]
fn finite_minmax(vals: impl IntoIterator<Item = f64>) -> Option<(f64, f64)> {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut any = false;
    for v in vals {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any = true;
        }
    }
    any.then_some((min_v, max_v))
}

#[cfg(feature = "cf")]
fn extract_cf_bounds(file: &NcFile, root: &NcGroup, rec: &mut CatalogFileRecord) {
    use crate::cf::{
        decode_times_exact, discover_coordinate_axes, discover_time_coordinates, CfAxisType,
    };

    fn qualify(group_path: &str, name: &str) -> String {
        if group_path.is_empty() {
            name.to_string()
        } else {
            format!("{group_path}/{name}")
        }
    }

    fn visit(file: &NcFile, group: &NcGroup, group_path: &str, rec: &mut CatalogFileRecord) {
        if rec.time_var.is_none() {
            if let Ok(time_coords) = discover_time_coordinates(group) {
                if let Some(tc) = time_coords
                    .into_iter()
                    .find(|t| t.dimension.size > 0 && t.variable.ndim() == 1)
                {
                    let var_path = qualify(group_path, &tc.variable.name);
                    let n = tc.dimension.size;
                    let first_sel = NcSliceInfo {
                        selections: vec![NcSliceInfoElem::Index(0)],
                    };
                    let last_sel = NcSliceInfo {
                        selections: vec![NcSliceInfoElem::Index(n - 1)],
                    };
                    let v0 = file
                        .read_variable_slice_unpacked_masked_with_options(
                            &var_path, &first_sel, false,
                        )
                        .ok()
                        .and_then(|a| a.iter().copied().next());
                    let v1 = if n == 1 {
                        v0
                    } else {
                        file.read_variable_slice_unpacked_masked_with_options(
                            &var_path, &last_sel, false,
                        )
                        .ok()
                        .and_then(|a| a.iter().copied().next())
                    };
                    rec.time_var = Some(var_path.clone());
                    rec.time_units = tc
                        .variable
                        .attribute("units")
                        .and_then(|a| a.value.as_string());
                    rec.time_calendar = Some(format_calendar(tc.time_ref.calendar).to_string());
                    let bounds = match (v0, v1) {
                        (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                            Some(if a <= b { (a, b) } else { (b, a) })
                        }
                        _ if n <= MAX_COORD_BBOX_ELEMENTS => file
                            .read_variable_unpacked_masked_with_options(&var_path, false)
                            .ok()
                            .and_then(|arr| finite_minmax(arr.iter().copied())),
                        _ => None,
                    };
                    if let Some((lo, hi)) = bounds {
                        rec.time_start_num = Some(lo);
                        rec.time_end_num = Some(hi);
                        if let Ok(decoded) = decode_times_exact(&[lo, hi], &tc.time_ref) {
                            if let (Some(dt0), Some(dt1)) = (decoded.first(), decoded.get(1)) {
                                rec.time_start = Some(dt0.to_string().replacen(' ', "T", 1));
                                rec.time_end = Some(dt1.to_string().replacen(' ', "T", 1));
                            }
                        }
                    }
                }
            }
        }

        if rec.lat_min.is_none() || rec.lon_min.is_none() {
            for axis in discover_coordinate_axes(group) {
                if axis.variable.ndim() != 1
                    || axis.dimension.size == 0
                    || axis.dimension.size > MAX_COORD_BBOX_ELEMENTS
                {
                    continue;
                }
                let var_path = qualify(group_path, &axis.variable.name);
                match axis.axis_type {
                    CfAxisType::Y if rec.lat_min.is_none() => {
                        if let Ok(arr) =
                            file.read_variable_unpacked_masked_with_options(&var_path, false)
                        {
                            if let Some((lo, hi)) = finite_minmax(arr.iter().copied()) {
                                rec.lat_min = Some(lo);
                                rec.lat_max = Some(hi);
                            }
                        }
                    }
                    CfAxisType::X if rec.lon_min.is_none() => {
                        if let Ok(arr) =
                            file.read_variable_unpacked_masked_with_options(&var_path, false)
                        {
                            if let Some((lo, hi)) = finite_minmax(arr.iter().copied()) {
                                rec.lon_min = Some(lo);
                                rec.lon_max = Some(hi);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if rec.time_var.is_some() && rec.lat_min.is_some() && rec.lon_min.is_some() {
            return;
        }
        for child in &group.groups {
            let child_path = qualify(group_path, &child.name);
            visit(file, child, &child_path, rec);
            if rec.time_var.is_some() && rec.lat_min.is_some() && rec.lon_min.is_some() {
                return;
            }
        }
    }

    visit(file, root, "", rec);
}

#[cfg(feature = "cf")]
fn format_calendar(cal: crate::cf::CfCalendar) -> &'static str {
    use crate::cf::CfCalendar;
    match cal {
        CfCalendar::Standard => "standard",
        CfCalendar::ProlepticGregorian => "proleptic_gregorian",
        CfCalendar::NoLeap => "noleap",
        CfCalendar::AllLeap => "all_leap",
        CfCalendar::Day360 => "360_day",
        CfCalendar::Julian => "julian",
        CfCalendar::None => "none",
    }
}

enum FileScanOutcome {
    Skipped,
    Record(Box<CatalogFileRecord>),
    Failed(CatalogScanError),
}

fn scan_one_file(path: &Path, options: &CatalogOptions) -> Result<FileScanOutcome> {
    let path_str = io_guard::display_clean_path(path);
    let meta = match fs::metadata(io_guard::normalize_open_path(path)) {
        Ok(m) => m,
        Err(err) => {
            if options.ignore_errors {
                return Ok(FileScanOutcome::Failed(CatalogScanError {
                    path: path_str,
                    message: err.to_string(),
                }));
            }
            return Err(Error::Io(err));
        }
    };
    let size = meta.len();
    let mtime_ns = meta.modified().map(system_time_to_ns).unwrap_or(0);
    if options
        .skip_unchanged
        .get(&path_str)
        .is_some_and(|&(prev_mtime, prev_size)| prev_mtime == mtime_ns && prev_size == size)
    {
        return Ok(FileScanOutcome::Skipped);
    }

    let open_opts = {
        let opts = NcOpenOptions {
            metadata_mode: NcMetadataMode::Lossy,
            ..Default::default()
        };
        #[cfg(feature = "archive")]
        let opts = {
            let mut with_archive = opts;
            with_archive.max_archive_bytes = options.max_archive_bytes;
            with_archive
        };
        opts
    };

    let file = match NcFile::open_with_options(path, open_opts) {
        Ok(f) => f,
        Err(err) => {
            if options.ignore_errors {
                return Ok(FileScanOutcome::Failed(CatalogScanError {
                    path: path_str,
                    message: err.to_string(),
                }));
            }
            return Err(err);
        }
    };
    let root = match file.root_group() {
        Ok(g) => g,
        Err(err) => {
            if options.ignore_errors {
                return Ok(FileScanOutcome::Failed(CatalogScanError {
                    path: path_str,
                    message: err.to_string(),
                }));
            }
            return Err(err);
        }
    };

    let mut groups = Vec::new();
    let mut dimensions = Vec::new();
    let mut variables = Vec::new();
    collect_group_tree(root, "/", &mut groups, &mut dimensions, &mut variables);
    let global_attrs = collect_global_attrs(root, options.attr_keys.as_deref());

    let rec = CatalogFileRecord {
        path: path_str,
        mtime_ns,
        size,
        format: crate::diff::format_label(file.format()).to_string(),
        groups,
        dimensions,
        variables,
        global_attrs,
        time_var: None,
        time_units: None,
        time_calendar: None,
        time_start: None,
        time_end: None,
        time_start_num: None,
        time_end_num: None,
        lat_min: None,
        lat_max: None,
        lon_min: None,
        lon_max: None,
    };

    #[cfg(feature = "cf")]
    let rec = {
        let mut enriched = rec;
        extract_cf_bounds(&file, root, &mut enriched);
        enriched
    };

    Ok(FileScanOutcome::Record(Box::new(rec)))
}

/// Scan files, directories, or glob patterns in parallel (when `rayon` is enabled).
pub fn scan_catalog(inputs: &[PathBuf], options: &CatalogOptions) -> Result<CatalogScanResult> {
    if options.num_threads == Some(0) {
        return Err(Error::InvalidData("num_threads must be >= 1".into()));
    }
    let files = expand_catalog_paths(inputs, options.recursive, options.include_archives)?;
    let seen_paths: Vec<String> = files
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    let outcomes: Result<Vec<FileScanOutcome>> = {
        #[cfg(feature = "rayon")]
        {
            if let Some(threads) = options.num_threads {
                if threads <= 1 || files.len() <= 1 {
                    files.iter().map(|p| scan_one_file(p, options)).collect()
                } else {
                    let pool = netcdf_parallel::build_pool(threads).map_err(|e| {
                        Error::InvalidData(format!("failed to build rayon pool: {e}"))
                    })?;
                    netcdf_parallel::par_try_map_in_pool(
                        Some(&pool),
                        files.len(),
                        &|idx| scan_one_file(&files[idx], options),
                        &|| Error::InvalidData("thread pool task did not execute".into()),
                    )
                }
            } else if files.len() <= 1 {
                files.iter().map(|p| scan_one_file(p, options)).collect()
            } else {
                netcdf_parallel::par_try_map_in_pool(
                    None,
                    files.len(),
                    &|idx| scan_one_file(&files[idx], options),
                    &|| Error::InvalidData("thread pool task did not execute".into()),
                )
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            files.iter().map(|p| scan_one_file(p, options)).collect()
        }
    };

    let mut result = CatalogScanResult {
        seen_paths,
        ..Default::default()
    };
    for outcome in outcomes? {
        match outcome {
            FileScanOutcome::Skipped => result.skipped += 1,
            FileScanOutcome::Record(rec) => result.records.push(*rec),
            FileScanOutcome::Failed(err) => result.errors.push(err),
        }
    }
    Ok(result)
}

#[cfg(all(test, feature = "cf"))]
mod tests {
    use super::*;
    use crate::classic::storage::ClassicStorage;
    use crate::classic::ClassicFile;
    use crate::types::{NcAttrValue, NcAttribute, NcDimension, NcType, NcVariable};
    use crate::{NcFileInner, NcFormat};

    #[test]
    fn extract_cf_bounds_unpacks_and_searches_subgroups() {
        let mut raw = Vec::new();
        let t_off = raw.len() as u64;
        for v in [0i16, 20] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        let lat_off = raw.len() as u64;
        for v in [-4500i16, 4500] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        let lon_off = raw.len() as u64;
        for v in [-9000i16, 9000] {
            raw.extend_from_slice(&v.to_be_bytes());
        }

        let make_coord =
            |name: &str, dim: NcDimension, attrs: Vec<NcAttribute>, off: u64| NcVariable {
                name: name.into(),
                dimensions: vec![dim],
                dtype: NcType::Short,
                attributes: attrs,
                data_offset: off,
                _data_size: 4,
                is_record_var: false,
                record_size: 0,
                chunk_shape: None,
            };
        let tdim = NcDimension {
            name: "time".into(),
            size: 2,
            is_unlimited: false,
        };
        let ydim = NcDimension {
            name: "lat".into(),
            size: 2,
            is_unlimited: false,
        };
        let xdim = NcDimension {
            name: "lon".into(),
            size: 2,
            is_unlimited: false,
        };
        let product = NcGroup {
            name: "PRODUCT".into(),
            dimensions: vec![tdim.clone(), ydim.clone(), xdim.clone()],
            variables: vec![
                make_coord(
                    "time",
                    tdim,
                    vec![
                        NcAttribute {
                            name: "units".into(),
                            value: NcAttrValue::Chars("days since 2000-01-01".into()),
                        },
                        NcAttribute {
                            name: "scale_factor".into(),
                            value: NcAttrValue::Doubles(vec![0.5]),
                        },
                        NcAttribute {
                            name: "add_offset".into(),
                            value: NcAttrValue::Doubles(vec![10.0]),
                        },
                    ],
                    t_off,
                ),
                make_coord(
                    "lat",
                    ydim,
                    vec![
                        NcAttribute {
                            name: "units".into(),
                            value: NcAttrValue::Chars("degrees_north".into()),
                        },
                        NcAttribute {
                            name: "scale_factor".into(),
                            value: NcAttrValue::Doubles(vec![0.01]),
                        },
                    ],
                    lat_off,
                ),
                make_coord(
                    "lon",
                    xdim,
                    vec![
                        NcAttribute {
                            name: "units".into(),
                            value: NcAttrValue::Chars("degrees_east".into()),
                        },
                        NcAttribute {
                            name: "scale_factor".into(),
                            value: NcAttrValue::Doubles(vec![0.01]),
                        },
                    ],
                    lon_off,
                ),
            ],
            attributes: vec![],
            groups: vec![],
        };
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![],
            attributes: vec![],
            groups: vec![product],
        };
        let file = NcFile {
            inner: NcFileInner::Classic(ClassicFile {
                format: NcFormat::Cdf5,
                root_group: root,
                storage: ClassicStorage::from_bytes(raw),
                numrecs: 0,
                record_stride: 0,
                max_read_bytes: usize::MAX,
                attr_raw_bytes: std::collections::HashMap::new(),
            }),
            format: NcFormat::Cdf5,
        };
        let mut rec = CatalogFileRecord {
            path: "subgroup.nc".into(),
            mtime_ns: 0,
            size: 0,
            format: "Cdf5".into(),
            groups: vec!["/PRODUCT".into()],
            dimensions: vec![],
            variables: vec![],
            global_attrs: vec![],
            time_var: None,
            time_units: None,
            time_calendar: None,
            time_start: None,
            time_end: None,
            time_start_num: None,
            time_end_num: None,
            lat_min: None,
            lat_max: None,
            lon_min: None,
            lon_max: None,
        };
        extract_cf_bounds(&file, file.root_group().unwrap(), &mut rec);
        assert_eq!(rec.time_var.as_deref(), Some("PRODUCT/time"));
        assert_eq!(rec.time_start_num, Some(10.0));
        assert_eq!(rec.time_end_num, Some(20.0));
        assert_eq!(rec.lat_min, Some(-45.0));
        assert_eq!(rec.lat_max, Some(45.0));
        assert_eq!(rec.lon_min, Some(-90.0));
        assert_eq!(rec.lon_max, Some(90.0));
    }
}
