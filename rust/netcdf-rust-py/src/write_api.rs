//! PyO3 bindings for bounded-memory slab-by-slab streaming writes via
//! [`StreamingNetcdfWriter`].

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use netcdf_core::{nc_complex128_type, nc_complex64_type, NcAttrValue, NcType};
use netcdf_ops::writer::{
    compute_packing_params, pack_f32_to_le_bytes, pack_f64_to_le_bytes, replace_file_with_retry,
    AtomicReplacePolicy, CfPackingConfig, DimensionId, NcArchivalProfile, NcWriteFormat,
    NcWriteOptions, QuantizeConfig, QuantizeMode, StreamingNcSchema, StreamingNetcdfWriter,
    VariableId,
};
use netcdf_ops::{common_parse_format, unique_temp_path, OpsError};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::compat_write::{
    extract_typed_attr, parse_endianness, resolve_variable_filters, writer_err_to_py,
};
use crate::exceptions::io_err_to_py;
use crate::ffi_detach::detach_serial;
use crate::filters::parse_deflate_profile_opt;
use crate::ops::{extract_byte_payload, extract_untagged_attr_value, parse_nc_type_name};

fn ops_err_to_py(err: OpsError) -> PyErr {
    match &err {
        OpsError::Io(io_err) => io_err_to_py(io_err, err.to_string()),
        OpsError::InvalidOption(_)
        | OpsError::SchemaMismatch(_)
        | OpsError::IncompatibleFormat { .. }
        | OpsError::Unsupported(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn parse_format_alias(raw: &str) -> PyResult<NcWriteFormat> {
    let norm = raw.trim().to_ascii_uppercase();
    let mapped = match norm.as_str() {
        "NETCDF3_64BIT" => "NETCDF3_64BIT_OFFSET",
        "AUTO_CLASSIC" | "AUTOCLASSIC" => "auto_classic",
        _ => raw,
    };
    common_parse_format(mapped).map_err(ops_err_to_py)
}

fn parse_stream_dtype(raw: &str) -> PyResult<NcType> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "s1" | "char" => Ok(NcType::Char),
        "c8" | "complex64" => Ok(nc_complex64_type()),
        "c16" | "complex128" => Ok(nc_complex128_type()),
        _ => parse_nc_type_name(raw),
    }
}

fn add_typed_var_path(
    schema: &mut StreamingNcSchema,
    path: &str,
    dims: &[DimensionId],
    dtype: &NcType,
) -> PyResult<VariableId> {
    let res = match dtype {
        NcType::Byte => schema.add_variable_path::<i8>(path, dims),
        NcType::UByte => schema.add_variable_path::<u8>(path, dims),
        NcType::Short => schema.add_variable_path::<i16>(path, dims),
        NcType::UShort => schema.add_variable_path::<u16>(path, dims),
        NcType::Int => schema.add_variable_path::<i32>(path, dims),
        NcType::UInt => schema.add_variable_path::<u32>(path, dims),
        NcType::Int64 => schema.add_variable_path::<i64>(path, dims),
        NcType::UInt64 => schema.add_variable_path::<u64>(path, dims),
        NcType::Float => schema.add_variable_path::<f32>(path, dims),
        NcType::Double => schema.add_variable_path::<f64>(path, dims),
        NcType::Char => {
            if path.contains('/') {
                return Err(PyValueError::new_err(format!(
                    "streaming char variable '{path}' in subgroup requires Nc4Editor path"
                )));
            }
            schema.add_char_variable(path, dims)
        }
        NcType::Compound { .. }
        | NcType::Enum { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. } => schema.add_user_defined_variable_path(path, dims, dtype.clone()),
        other => {
            return Err(PyValueError::new_err(format!(
                "streaming writer does not support variable '{path}' with dtype {other:?}"
            )));
        }
    };
    res.map_err(writer_err_to_py)
}

fn set_schema_fill_le(
    schema: &mut StreamingNcSchema,
    vid: VariableId,
    dtype: &NcType,
    raw: &[u8],
) -> PyResult<()> {
    macro_rules! put {
        ($ty:ty, $n:expr, $conv:expr) => {{
            let arr: [u8; $n] = raw
                .try_into()
                .map_err(|_| PyValueError::new_err("fill value byte length mismatch"))?;
            schema
                .set_variable_fill_value(vid, $conv(arr))
                .map_err(writer_err_to_py)
        }};
    }
    match dtype {
        NcType::Byte => put!(i8, 1, i8::from_le_bytes),
        NcType::UByte => put!(u8, 1, u8::from_le_bytes),
        NcType::Char => {
            let s = String::from_utf8(raw.to_vec())
                .map_err(|_| PyValueError::new_err("char _FillValue must be valid UTF-8"))?;
            schema
                .add_variable_attribute(vid, "_FillValue", NcAttrValue::Chars(s))
                .map_err(writer_err_to_py)
        }
        NcType::Short => put!(i16, 2, i16::from_le_bytes),
        NcType::UShort => put!(u16, 2, u16::from_le_bytes),
        NcType::Int => put!(i32, 4, i32::from_le_bytes),
        NcType::UInt => put!(u32, 4, u32::from_le_bytes),
        NcType::Int64 => put!(i64, 8, i64::from_le_bytes),
        NcType::UInt64 => put!(u64, 8, u64::from_le_bytes),
        NcType::Float => put!(f32, 4, f32::from_le_bytes),
        NcType::Double => put!(f64, 8, f64::from_le_bytes),
        other => Err(PyValueError::new_err(format!(
            "fill_value_le unsupported for streaming dtype {other:?}"
        ))),
    }
}

fn set_schema_packing_fill(
    schema: &mut StreamingNcSchema,
    vid: VariableId,
    cfg: &CfPackingConfig,
) -> PyResult<()> {
    let (_min_v, _max_v, fill_v) = cfg.validate_and_bounds().map_err(writer_err_to_py)?;
    let res = match cfg.target_dtype {
        NcType::Byte => schema.set_variable_fill_value(vid, fill_v as i8),
        NcType::UByte => schema.set_variable_fill_value(vid, fill_v as u8),
        NcType::Short => schema.set_variable_fill_value(vid, fill_v as i16),
        NcType::UShort => schema.set_variable_fill_value(vid, fill_v as u16),
        NcType::Int => schema.set_variable_fill_value(vid, fill_v as i32),
        ref other => {
            return Err(PyValueError::new_err(format!(
                "unsupported packing target dtype {other:?}"
            )));
        }
    };
    res.map_err(writer_err_to_py)
}

fn apply_var_filters(
    schema: &mut StreamingNcSchema,
    vid: VariableId,
    dtype: &NcType,
    chunks: Option<&[u64]>,
    vd: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let get_opt = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(vd.get_item(k)?.filter(|o| !o.is_none()))
    };
    let deflate_level: Option<u8> = get_opt("deflate_level")?.map(|o| o.extract()).transpose()?;
    let shuffle: bool = get_opt("shuffle")?
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let fletcher32: bool = get_opt("fletcher32")?
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let compression: Option<String> = get_opt("compression")?.map(|o| o.extract()).transpose()?;
    let complevel: Option<u32> = get_opt("complevel")?.map(|o| o.extract()).transpose()?;
    let blosc_shuffle: Option<i64> = get_opt("blosc_shuffle")?.map(|o| o.extract()).transpose()?;
    let blocksize: Option<u32> = get_opt("blocksize")?.map(|o| o.extract()).transpose()?;
    let deflate_profile = parse_deflate_profile_opt(vd.get_item("deflate_profile")?.as_ref())?;

    let (eff_shuffle, eff_deflate, eff_fletcher32, extra) = resolve_variable_filters(
        compression.as_deref(),
        complevel,
        blosc_shuffle,
        blocksize,
        deflate_level,
        shuffle,
        fletcher32,
        chunks,
        None,
        dtype.size().unwrap_or(1).max(1),
    )?;
    if let Some(dp) = deflate_profile {
        schema
            .set_variable_deflate_profile(vid, dp)
            .map_err(writer_err_to_py)?;
    }
    if let Some(level) = eff_deflate {
        schema
            .set_variable_deflate(vid, Some(level), eff_shuffle)
            .map_err(writer_err_to_py)?;
    } else if eff_shuffle {
        schema
            .set_variable_shuffle(vid, true)
            .map_err(writer_err_to_py)?;
    }
    if eff_fletcher32 {
        schema
            .set_variable_fletcher32(vid, true)
            .map_err(writer_err_to_py)?;
    }
    for flt in extra {
        schema
            .add_variable_filter(vid, flt)
            .map_err(writer_err_to_py)?;
    }
    Ok(())
}

fn parse_packing_dict(pd: &Bound<'_, PyDict>, input_dtype: &NcType) -> PyResult<CfPackingConfig> {
    if !matches!(input_dtype, NcType::Float | NcType::Double) {
        return Err(PyValueError::new_err(format!(
            "CF packing requires Float or Double input dtype, got {input_dtype:?}"
        )));
    }
    let target_str: String = pd
        .get_item("target_dtype")?
        .ok_or_else(|| PyValueError::new_err("packing dict missing 'target_dtype'"))?
        .extract()?;
    let target_dtype = parse_nc_type_name(&target_str)?;
    let auto_pack: bool = pd
        .get_item("auto_pack")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let scale_opt: Option<f64> = pd
        .get_item("scale_factor")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    let offset_opt: Option<f64> = pd
        .get_item("add_offset")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    if auto_pack && (scale_opt.is_none() || offset_opt.is_none()) {
        return Err(PyValueError::new_err(
            "auto_pack=True requires resolved scale_factor and add_offset before StreamingNcWriter",
        ));
    }
    let scale_factor = scale_opt.unwrap_or(1.0);
    let add_offset = offset_opt.unwrap_or(0.0);
    let fill_value: Option<i64> = pd
        .get_item("fill_value")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    let allow_saturate: bool = pd
        .get_item("allow_saturate")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let mut cfg = CfPackingConfig::new(target_dtype, scale_factor, add_offset);
    cfg.fill_value = fill_value;
    cfg.allow_saturate = allow_saturate;
    cfg.validate_and_bounds().map_err(writer_err_to_py)?;
    Ok(cfg)
}

fn pack_slab_le(input_dtype: &NcType, raw_le: &[u8], cfg: &CfPackingConfig) -> PyResult<Vec<u8>> {
    match input_dtype {
        NcType::Double => {
            if !raw_le.len().is_multiple_of(8) {
                return Err(PyValueError::new_err(
                    "float64 slab byte length must be a multiple of 8",
                ));
            }
            let (chunks, _) = raw_le.as_chunks::<8>();
            let vals: Vec<f64> = chunks.iter().map(|c| f64::from_le_bytes(*c)).collect();
            pack_f64_to_le_bytes(&vals, cfg).map_err(writer_err_to_py)
        }
        NcType::Float => {
            if !raw_le.len().is_multiple_of(4) {
                return Err(PyValueError::new_err(
                    "float32 slab byte length must be a multiple of 4",
                ));
            }
            let (chunks, _) = raw_le.as_chunks::<4>();
            let vals: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
            pack_f32_to_le_bytes(&vals, cfg).map_err(writer_err_to_py)
        }
        other => Err(PyValueError::new_err(format!(
            "CF packing requires Float or Double input dtype, got {other:?}"
        ))),
    }
}

type GroupAttrEntry<'py> = (String, String, Option<String>, Bound<'py, PyAny>);

struct StreamVarEntry {
    id: VariableId,
    input_dtype: NcType,
    packing: Option<CfPackingConfig>,
}

struct WriterState {
    writer: Option<StreamingNetcdfWriter<File>>,
    vars: BTreeMap<String, StreamVarEntry>,
    final_path: PathBuf,
    tmp_path: Option<PathBuf>,
    file_space_page_size: Option<u64>,
    verify_on_close: bool,
    committed: bool,
    windows_written: usize,
}

impl Drop for WriterState {
    fn drop(&mut self) {
        self.writer.take();
        if !self.committed {
            if let Some(ref tmp) = self.tmp_path {
                let _ = std::fs::remove_file(tmp);
            }
        }
    }
}

/// Bounded-memory streaming NetCDF writer accepting N-D hyperslabs directly
/// into `StreamingNetcdfWriter::write_slab_bytes`.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct StreamingNcWriter {
    inner: Mutex<Option<WriterState>>,
}

#[pymethods]
impl StreamingNcWriter {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        dims,
        vars,
        *,
        groups=None,
        attrs=None,
        global_attrs=None,
        format="NETCDF4",
        fill_mode="fill",
        cloud_optimized=false,
        file_space_page_size=None,
        profile=None,
        verify_on_close=None,
        atomic=true,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors StreamingNcSchema + to_netcdf/datatree_to_netcdf writer metadata"
    )]
    fn create<'py>(
        py: Python<'py>,
        path: &str,
        dims: Vec<(String, u64, bool)>,
        vars: Vec<Bound<'py, PyDict>>,
        groups: Option<Vec<String>>,
        attrs: Option<Vec<GroupAttrEntry<'py>>>,
        global_attrs: Option<Bound<'py, PyDict>>,
        format: &str,
        fill_mode: &str,
        cloud_optimized: bool,
        file_space_page_size: Option<u64>,
        profile: Option<&str>,
        verify_on_close: Option<bool>,
        atomic: bool,
    ) -> PyResult<Self> {
        let parsed_format = parse_format_alias(format)?;
        let mut schema = StreamingNcSchema::new();
        match fill_mode.trim().to_ascii_lowercase().as_str() {
            "fill" => {
                schema.set_fill_on();
            }
            "no_fill" | "nofill" => {
                schema.set_fill_off();
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported fill_mode '{other}'"
                )));
            }
        }
        if cloud_optimized {
            schema.set_cloud_optimized(true);
        }
        if let Some(page_size) = file_space_page_size {
            schema
                .set_file_space_page_size(page_size)
                .map_err(writer_err_to_py)?;
        }
        if let Some(pname) = profile {
            let mut prof = NcArchivalProfile::from_name(pname).map_err(writer_err_to_py)?;
            if let Some(v) = verify_on_close {
                prof = prof.with_verify_on_close(v);
            }
            schema.set_archival_profile(Some(prof));
        } else if let Some(v) = verify_on_close {
            schema.set_verify_on_close(v);
        }
        let eff_verify = verify_on_close
            .unwrap_or_else(|| schema.archival_profile().is_some_and(|p| p.verify_on_close));

        let mut dim_map: BTreeMap<String, DimensionId> = BTreeMap::new();
        for (raw_name, size, is_unlim) in dims {
            let key = raw_name.trim_matches('/').to_string();
            let did = if is_unlim {
                schema.add_unlimited_dimension_path(&key)
            } else {
                schema.add_dimension_path(&key, size)
            }
            .map_err(writer_err_to_py)?;
            dim_map.insert(key, did);
        }

        if let Some(group_list) = groups {
            for raw_grp in group_list {
                let gkey = raw_grp.trim_matches('/');
                if !gkey.is_empty() {
                    schema.add_group(gkey).map_err(writer_err_to_py)?;
                }
            }
        }

        if let Some(gdict) = global_attrs {
            for (k, v) in gdict.iter() {
                let aname: String = k.extract()?;
                let aval = extract_untagged_attr_value(&v)?;
                schema
                    .add_attribute(aname, aval)
                    .map_err(writer_err_to_py)?;
            }
        }

        if let Some(attr_list) = attrs {
            for (raw_gp, aname, tag, val) in attr_list {
                let attr = extract_typed_attr(aname, tag.as_deref(), &val)?;
                let gkey = raw_gp.trim_matches('/');
                if gkey.is_empty() {
                    schema
                        .add_attribute(attr.name, attr.value)
                        .map_err(writer_err_to_py)?;
                } else {
                    schema
                        .add_group_attribute(gkey, attr.name, attr.value)
                        .map_err(writer_err_to_py)?;
                }
            }
        }

        let mut var_entries: BTreeMap<String, StreamVarEntry> = BTreeMap::new();
        for vd in vars {
            let raw_name: String = vd
                .get_item("name")?
                .ok_or_else(|| PyValueError::new_err("variable dict missing 'name'"))?
                .extract()?;
            let vkey = raw_name.trim_matches('/').to_string();
            let raw_dims: Vec<String> = vd
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("variable dict missing 'dims'"))?
                .extract()?;
            let mut dim_ids = Vec::with_capacity(raw_dims.len());
            for dn in raw_dims {
                let dkey = dn.trim_matches('/');
                let id = dim_map.get(dkey).copied().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "variable '{vkey}' references unknown dim '{dkey}'"
                    ))
                })?;
                dim_ids.push(id);
            }
            let dtype_str: String = vd
                .get_item("dtype")?
                .ok_or_else(|| PyValueError::new_err("variable dict missing 'dtype'"))?
                .extract()?;
            let input_dtype = parse_stream_dtype(&dtype_str)?;

            let packing = vd
                .get_item("packing")?
                .filter(|o| !o.is_none())
                .map(|o| parse_packing_dict(o.cast::<PyDict>()?, &input_dtype))
                .transpose()?;
            let schema_dtype = packing
                .as_ref()
                .map_or_else(|| input_dtype.clone(), |p| p.target_dtype.clone());

            let vid = add_typed_var_path(&mut schema, &vkey, &dim_ids, &schema_dtype)?;

            let chunks = vd
                .get_item("chunksizes")?
                .filter(|o| !o.is_none())
                .map(|o| o.extract::<Vec<u64>>())
                .transpose()?
                .or_else(|| {
                    vd.get_item("chunks")
                        .ok()
                        .flatten()
                        .filter(|o| !o.is_none())
                        .and_then(|o| o.extract::<Vec<u64>>().ok())
                });
            if let Some(ref cs) = chunks {
                schema
                    .set_variable_chunking(vid, cs.clone())
                    .map_err(writer_err_to_py)?;
            }

            apply_var_filters(&mut schema, vid, &schema_dtype, chunks.as_deref(), &vd)?;

            let endian_str: Option<String> = vd
                .get_item("byte_order")?
                .filter(|o| !o.is_none())
                .map(|o| o.extract())
                .transpose()?
                .or_else(|| {
                    vd.get_item("endian")
                        .ok()
                        .flatten()
                        .filter(|o| !o.is_none())
                        .and_then(|o| o.extract::<String>().ok())
                });
            if endian_str.is_some() {
                schema
                    .set_variable_endianness(vid, parse_endianness(endian_str.as_deref())?)
                    .map_err(writer_err_to_py)?;
            }

            let no_fill: bool = vd
                .get_item("no_fill")?
                .filter(|o| !o.is_none())
                .map(|o| o.extract())
                .transpose()?
                .unwrap_or(false);
            if no_fill && packing.is_none() {
                schema
                    .set_variable_no_fill(vid, true)
                    .map_err(writer_err_to_py)?;
            } else if let Some(ref pack) = packing {
                set_schema_packing_fill(&mut schema, vid, pack)?;
            } else if let Some(fv_le) = vd
                .get_item("fill_value_le")?
                .filter(|o| !o.is_none())
                .map(|o| o.extract::<Vec<u8>>())
                .transpose()?
            {
                set_schema_fill_le(&mut schema, vid, &schema_dtype, &fv_le)?;
            }

            if let Some(qobj) = vd.get_item("quantize")?.filter(|o| !o.is_none()) {
                let qd = qobj.cast::<PyDict>()?;
                let mode_str: String = qd
                    .get_item("mode")?
                    .ok_or_else(|| PyValueError::new_err("quantize dict missing 'mode'"))?
                    .extract()?;
                let mode = QuantizeMode::parse(&mode_str)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let precision: u8 = qd
                    .get_item("precision")?
                    .ok_or_else(|| PyValueError::new_err("quantize dict missing 'precision'"))?
                    .extract()?;
                let write_cf_metadata: bool = qd
                    .get_item("write_cf_metadata")?
                    .filter(|o| !o.is_none())
                    .map(|o| o.extract())
                    .transpose()?
                    .unwrap_or(false);
                schema
                    .set_variable_quantize(
                        vid,
                        QuantizeConfig::new(mode, precision).with_cf_metadata(write_cf_metadata),
                    )
                    .map_err(writer_err_to_py)?;
            }

            if let Some(attrs_obj) = vd.get_item("attrs")?.filter(|o| !o.is_none()) {
                if let Ok(adict) = attrs_obj.cast::<PyDict>() {
                    for (k, v) in adict.iter() {
                        let aname: String = k.extract()?;
                        if aname == "_FillValue"
                            || (packing.is_some()
                                && (aname == "scale_factor" || aname == "add_offset"))
                        {
                            continue;
                        }
                        let aval = extract_untagged_attr_value(&v)?;
                        schema
                            .add_variable_attribute(vid, aname, aval)
                            .map_err(writer_err_to_py)?;
                    }
                } else if let Ok(alist) = attrs_obj.cast::<PyList>() {
                    for item in alist.iter() {
                        let tup = item.cast::<PyTuple>()?;
                        let aname: String = tup.get_item(0)?.extract()?;
                        if aname == "_FillValue"
                            || (packing.is_some()
                                && (aname == "scale_factor" || aname == "add_offset"))
                        {
                            continue;
                        }
                        let tag: Option<String> = tup.get_item(1)?.extract()?;
                        let val = tup.get_item(2)?;
                        let attr = extract_typed_attr(aname, tag.as_deref(), &val)?;
                        schema
                            .add_variable_attribute(vid, attr.name, attr.value)
                            .map_err(writer_err_to_py)?;
                    }
                } else {
                    return Err(PyTypeError::new_err(
                        "variable 'attrs' must be a dict or list of typed tuples",
                    ));
                }
            }

            if let Some(ref pack) = packing {
                for cf_attr in pack.cf_attributes().map_err(writer_err_to_py)? {
                    if cf_attr.name != "_FillValue" {
                        schema
                            .add_variable_attribute(vid, cf_attr.name, cf_attr.value)
                            .map_err(writer_err_to_py)?;
                    }
                }
            }

            var_entries.insert(
                vkey,
                StreamVarEntry {
                    id: vid,
                    input_dtype,
                    packing,
                },
            );
        }

        let final_path = PathBuf::from(path);
        let parent = final_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let tmp_path = if atomic {
            let stem = final_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("output");
            Some(unique_temp_path(&parent, stem, ".tmp"))
        } else {
            None
        };
        let open_path = tmp_path.as_ref().unwrap_or(&final_path).clone();
        let writer = detach_serial(py, move || {
            std::fs::create_dir_all(&parent).map_err(|e| PyIOError::new_err(e.to_string()))?;
            StreamingNetcdfWriter::create_path(
                &open_path,
                schema,
                NcWriteOptions {
                    format: parsed_format,
                },
            )
            .map_err(writer_err_to_py)
        })?;

        Ok(Self {
            inner: Mutex::new(Some(WriterState {
                writer: Some(writer),
                vars: var_entries,
                final_path,
                tmp_path,
                file_space_page_size,
                verify_on_close: eff_verify,
                committed: false,
                windows_written: 0,
            })),
        })
    }

    fn write_slab_bytes(
        &self,
        py: Python<'_>,
        var_name: &str,
        origin: Vec<u64>,
        shape: Vec<u64>,
        dtype: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let key = var_name.trim_matches('/').to_string();
        let slab_dtype = parse_stream_dtype(dtype)?;
        let payload = extract_byte_payload(py, data)?;
        detach_serial(py, move || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("StreamingNcWriter lock poisoned"))?;
            let state = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("StreamingNcWriter is closed"))?;
            let entry = state.vars.get(&key).ok_or_else(|| {
                PyValueError::new_err(format!("unknown streaming variable '{key}'"))
            })?;
            let writer = state
                .writer
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("StreamingNcWriter already finished"))?;
            if let Some(ref pack) = entry.packing {
                if slab_dtype != entry.input_dtype {
                    return Err(PyTypeError::new_err(format!(
                        "variable '{key}' packing expects {:?} slab, got {slab_dtype:?}",
                        entry.input_dtype
                    )));
                }
                let packed = pack_slab_le(&entry.input_dtype, payload.as_slice(), pack)?;
                writer
                    .write_slab_bytes(entry.id, &origin, &shape, &pack.target_dtype, &packed)
                    .map_err(writer_err_to_py)?;
            } else {
                writer
                    .write_slab_bytes(entry.id, &origin, &shape, &slab_dtype, payload.as_slice())
                    .map_err(writer_err_to_py)?;
            }
            state.windows_written = state.windows_written.saturating_add(1);
            Ok(())
        })
    }

    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let (final_path, fmt_str, windows_written, page_size) = detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("StreamingNcWriter lock poisoned"))?;
            let mut state = guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("StreamingNcWriter is closed"))?;
            let writer = state
                .writer
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("StreamingNcWriter already finished"))?;
            let fmt = writer.format();
            let file = if state.verify_on_close {
                writer.finish_verified().map_err(writer_err_to_py)?
            } else {
                writer.finish().map_err(writer_err_to_py)?
            };
            file.sync_all()
                .map_err(|e| PyIOError::new_err(e.to_string()))?;
            drop(file);
            if let Some(ref tmp) = state.tmp_path {
                crate::batch_manifest::invalidate_shared_cache_path(&state.final_path);
                replace_file_with_retry(tmp, &state.final_path, AtomicReplacePolicy::default())
                    .map_err(|e| PyIOError::new_err(e.to_string()))?;
            }
            crate::batch_manifest::invalidate_shared_cache_path(&state.final_path);
            state.committed = true;
            Ok::<_, PyErr>((
                state.final_path.display().to_string(),
                format!("{fmt:?}"),
                state.windows_written,
                state.file_space_page_size,
            ))
        })?;
        let d = PyDict::new(py);
        d.set_item("output_path", final_path)?;
        d.set_item("format", fmt_str)?;
        d.set_item("windows_written", windows_written)?;
        d.set_item("file_space_page_size", page_size)?;
        d.set_item("appended_dim", py.None())?;
        d.set_item("appended_count", 0u64)?;
        Ok(d.unbind())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("StreamingNcWriter lock poisoned"))?;
            drop(guard.take());
            Ok(())
        })
    }
}

/// Derive CF linear packing ``(scale_factor, add_offset, fill_value)`` from
/// precomputed global finite ``(vmin, vmax)`` bounds using the exact Rust
/// ``usable_range`` formula.
#[pyfunction]
#[pyo3(signature = (vmin, vmax, target_dtype, fill_value=None))]
fn compute_cf_packing_params(
    vmin: Option<f64>,
    vmax: Option<f64>,
    target_dtype: &str,
    fill_value: Option<i64>,
) -> PyResult<(f64, f64, i64)> {
    let target = parse_nc_type_name(target_dtype)?;
    let cfg = match (vmin, vmax) {
        (Some(lo), Some(hi)) => compute_packing_params(&[lo, hi], target, fill_value),
        _ => compute_packing_params(&[], target, fill_value),
    }
    .map_err(writer_err_to_py)?;
    let (_, _, eff_fill) = cfg.validate_and_bounds().map_err(writer_err_to_py)?;
    Ok((cfg.scale_factor, cfg.add_offset, eff_fill))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StreamingNcWriter>()?;
    m.add_function(wrap_pyfunction!(compute_cf_packing_params, m)?)?;
    Ok(())
}
