//! Thin PyO3 bindings exposing pure-Rust `netcdf-nczarr` and `netcdf-dap` to Python.
//!
//! Zero protocol logic is duplicated here: all metadata parsing, codecs, sharding,
//! constraint-expression builders, wire decoding, and direct HTTP/1.1 I/O delegate
//! straight to `netcdf_reader::netcdf_nczarr` and `netcdf_reader::netcdf_dap` with
//! the GIL released via `py.detach`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::ffi_detach::{detach_scoped, detach_serial};

use netcdf_core::{NcAttrValue, NcAttribute, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType};
use netcdf_reader::netcdf_dap::signing::{
    is_object_store_uri, resolve_object_store_uri, ObjectStoreConfig, SigningTransport,
};
use netcdf_reader::netcdf_dap::{
    self, parse_content_length_value, parse_content_range_header, ChecksumMode, DapArray,
    DapClientOptions, DapData, DapDataset, DapLimits, DapRequest, DapTransport, DapVarKind,
    DapVersion, HttpClientConfig, RetryPolicy, StdHttpTransport,
};
use netcdf_reader::netcdf_nczarr::{
    self, parse_nczarr_uri, BloscCname, BloscShuffle, ByteRange, CodecLimits, CodecSpec,
    DirectoryStore, Endian, IndexLocation, MemoryStore, NczarrDataset, NczarrWriter, ObjectStore,
    ObjectStoreAdapter, OpenOptions, ShardingConfig, StoreKind, VariableSpec, WriteOptions,
    ZarrDType, ZarrFormat, ZarrStore, ZipCompression, ZipStore, ZipStoreWriter,
};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::exceptions::{
    enrich_resource_limit, io_err_to_py, ChecksumError, DatasetNotFoundError, GroupNotFoundError,
    NetcdfError, ResourceLimitError, SliceOutOfBoundsError, UnsupportedEncodingError,
};
use crate::indexing::{
    checked_shape_elems, parse_outer_axes, row_major_strides_checked, AxisSelection,
};
use crate::{
    array_to_object_py, attrs_to_py_dict, build_filter_dict, build_storage_meta_dict,
    build_v2_var_dict, bytes_to_numpy_array, dims_to_py_list, empty_object_array_py, nc_type_str,
    parse_selections, qualify_var_path, validate_num_threads, validate_schema_version,
    var_to_py_tuple,
};

fn is_nczarr_limit_msg(msg: &str) -> bool {
    msg.contains("exceeds max_chunk_bytes")
        || msg.contains("exceeds max_metadata_bytes")
        || msg.contains("exceeds max_zip_entry_bytes")
        || msg.contains("exceeds max_zip_entries")
        || msg.contains("exceeds limit (")
        || msg.contains("exceeds safety limit")
}

fn nczarr_err_to_py(err: netcdf_nczarr::Error) -> PyErr {
    let msg = err.to_string();
    match err {
        netcdf_nczarr::Error::Io(io_err) => io_err_to_py(&io_err, msg),
        netcdf_nczarr::Error::NotFound(_) => {
            if msg.contains("variable '") {
                DatasetNotFoundError::new_err(msg)
            } else if msg.contains("group '") {
                GroupNotFoundError::new_err(msg)
            } else {
                PyFileNotFoundError::new_err(msg)
            }
        }
        netcdf_nczarr::Error::ChecksumMismatch { .. } => ChecksumError::new_err(msg),
        netcdf_nczarr::Error::UnsupportedCodec(_) | netcdf_nczarr::Error::UnsupportedType(_) => {
            UnsupportedEncodingError::new_err(msg)
        }
        netcdf_nczarr::Error::InvalidShape(_) => {
            if msg.contains("out of bounds") {
                SliceOutOfBoundsError::new_err(msg)
            } else {
                PyValueError::new_err(msg)
            }
        }
        netcdf_nczarr::Error::InvalidMetadata(_)
        | netcdf_nczarr::Error::Codec(_)
        | netcdf_nczarr::Error::InvalidArchive(_)
            if is_nczarr_limit_msg(&msg) =>
        {
            ResourceLimitError::new_err(enrich_resource_limit(&msg))
        }
        netcdf_nczarr::Error::InvalidUri(_)
        | netcdf_nczarr::Error::InvalidKey(_)
        | netcdf_nczarr::Error::InvalidMetadata(_)
        | netcdf_nczarr::Error::Codec(_)
        | netcdf_nczarr::Error::InvalidArchive(_)
        | netcdf_nczarr::Error::InvalidArgument(_)
        | netcdf_nczarr::Error::ReadOnlyStore(_) => PyValueError::new_err(msg),
        netcdf_nczarr::Error::Core(_)
        | netcdf_nczarr::Error::Planner(_)
        | netcdf_nczarr::Error::Json(_) => NetcdfError::new_err(msg),
    }
}

fn dap_err_to_py(err: netcdf_dap::Error) -> PyErr {
    let msg = err.to_string();
    match err {
        netcdf_dap::Error::Io(io_err) => io_err_to_py(&io_err, msg),
        netcdf_dap::Error::NotFound(_) => DatasetNotFoundError::new_err(msg),
        netcdf_dap::Error::ChecksumMismatch { .. } => ChecksumError::new_err(msg),
        netcdf_dap::Error::LimitExceeded { .. } => {
            ResourceLimitError::new_err(enrich_resource_limit(&msg))
        }
        netcdf_dap::Error::Unsupported(_) => UnsupportedEncodingError::new_err(msg),
        netcdf_dap::Error::InvalidUrl(_)
        | netcdf_dap::Error::InvalidConstraint(_)
        | netcdf_dap::Error::InvalidDds(_)
        | netcdf_dap::Error::InvalidDas(_)
        | netcdf_dap::Error::InvalidDmr(_)
        | netcdf_dap::Error::InvalidPayload(_) => PyValueError::new_err(msg),
        netcdf_dap::Error::RemoteError { .. } | netcdf_dap::Error::HttpStatus { .. } => {
            PyOSError::new_err(msg)
        }
        netcdf_dap::Error::Core(_) => NetcdfError::new_err(msg),
    }
}

fn validate_duration(name: &str, secs: f64, allow_zero: bool) -> PyResult<Duration> {
    let invalid = !secs.is_finite() || if allow_zero { secs < 0.0 } else { secs <= 0.0 };
    if invalid {
        let qual = if allow_zero {
            "non-negative"
        } else {
            "positive"
        };
        return Err(PyValueError::new_err(format!(
            "{name} must be a finite {qual} number of seconds, got {secs}"
        )));
    }
    Ok(Duration::from_secs_f64(secs))
}

fn zarr_format_str(fmt: ZarrFormat) -> &'static str {
    match fmt {
        ZarrFormat::ZarrV2 => "ZARR_V2",
        ZarrFormat::NczarrV2 => "NCZARR_V2",
        ZarrFormat::ZarrV3 => "ZARR_V3",
    }
}

fn parse_zarr_format(raw: &str) -> PyResult<ZarrFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nczarr" | "nczarr_v2" | "nczarr2" => Ok(ZarrFormat::NczarrV2),
        "zarr_v2" | "zarrv2" | "zarr2" | "v2" => Ok(ZarrFormat::ZarrV2),
        "zarr_v3" | "zarrv3" | "zarr3" | "v3" | "zarr" => Ok(ZarrFormat::ZarrV3),
        other => Err(PyValueError::new_err(format!(
            "unsupported Zarr format '{other}'; expected 'nczarr_v2', 'zarr_v2', or 'zarr_v3'"
        ))),
    }
}

fn parse_dap_version(raw: Option<&str>) -> PyResult<Option<DapVersion>> {
    match raw {
        None => Ok(None),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(None),
            "dap2" | "2" => Ok(Some(DapVersion::Dap2)),
            "dap4" | "4" => Ok(Some(DapVersion::Dap4)),
            other => Err(PyValueError::new_err(format!(
                "unsupported DAP version '{other}'; expected 'dap2', 'dap4', or None"
            ))),
        },
    }
}

fn parse_checksum_mode(raw: &str) -> PyResult<ChecksumMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "verify" => Ok(ChecksumMode::Verify),
        "skip" => Ok(ChecksumMode::Skip),
        "none" | "off" | "false" => Ok(ChecksumMode::None),
        other => Err(PyValueError::new_err(format!(
            "unsupported dap4_checksum mode '{other}'; expected 'verify', 'skip', or 'none'"
        ))),
    }
}

fn parse_zarr_dtype(raw: &str) -> PyResult<(ZarrDType, Endian)> {
    let trimmed = raw.trim();
    if trimmed.starts_with('<')
        || trimmed.starts_with('>')
        || trimmed.starts_with('|')
        || trimmed.starts_with('=')
    {
        return ZarrDType::parse_v2(trimmed).map_err(nczarr_err_to_py);
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Ok(dt) = ZarrDType::parse_v3(&lower) {
        return Ok((dt, Endian::Little));
    }
    let dt = match lower.as_str() {
        "b1" => ZarrDType::Bool,
        "i1" => ZarrDType::Int8,
        "u1" => ZarrDType::UInt8,
        "i2" => ZarrDType::Int16,
        "u2" => ZarrDType::UInt16,
        "i4" => ZarrDType::Int32,
        "u4" => ZarrDType::UInt32,
        "i8" => ZarrDType::Int64,
        "u8" => ZarrDType::UInt64,
        "f4" => ZarrDType::Float32,
        "f8" => ZarrDType::Float64,
        "str" | "o" | "object" => ZarrDType::VLenString,
        other if other.starts_with('s') => {
            let n = other
                .get(1..)
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| PyValueError::new_err(format!("invalid dtype '{trimmed}'")))?;
            ZarrDType::FixedBytes(n)
        }
        other if other.starts_with('u') => {
            let n = other
                .get(1..)
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| PyValueError::new_err(format!("invalid dtype '{trimmed}'")))?;
            ZarrDType::FixedString(n)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported Zarr dtype '{trimmed}'"
            )))
        }
    };
    Ok((dt, Endian::Little))
}

fn nc_tag_numpy_descr(tag: &str, little_endian: bool) -> Option<&'static str> {
    match tag {
        "b1" => Some("b1"),
        "i1" => Some("i1"),
        "u1" => Some("u1"),
        "S1" => Some("|S1"),
        "i2" => Some(if little_endian { "<i2" } else { "=i2" }),
        "u2" => Some(if little_endian { "<u2" } else { "=u2" }),
        "i4" => Some(if little_endian { "<i4" } else { "=i4" }),
        "u4" => Some(if little_endian { "<u4" } else { "=u4" }),
        "i8" => Some(if little_endian { "<i8" } else { "=i8" }),
        "u8" => Some(if little_endian { "<u8" } else { "=u8" }),
        "f4" => Some(if little_endian { "<f4" } else { "=f4" }),
        "f8" => Some(if little_endian { "<f8" } else { "=f8" }),
        _ => None,
    }
}

fn zarr_dtype_tag(dtype: &ZarrDType) -> String {
    match dtype {
        ZarrDType::Bool => "b1".to_string(),
        ZarrDType::Int8 => "i1".to_string(),
        ZarrDType::UInt8 => "u1".to_string(),
        ZarrDType::Int16 => "i2".to_string(),
        ZarrDType::UInt16 => "u2".to_string(),
        ZarrDType::Int32 => "i4".to_string(),
        ZarrDType::UInt32 => "u4".to_string(),
        ZarrDType::Int64 => "i8".to_string(),
        ZarrDType::UInt64 => "u8".to_string(),
        ZarrDType::Float32 => "f4".to_string(),
        ZarrDType::Float64 => "f8".to_string(),
        ZarrDType::FixedBytes(1) => "S1".to_string(),
        ZarrDType::FixedBytes(n) => format!("|S{n}"),
        ZarrDType::FixedString(n) => format!("<U{n}"),
        ZarrDType::VLenString => "object".to_string(),
    }
}

fn zarr_dtype_numpy_descr(dtype: &ZarrDType) -> String {
    match dtype {
        ZarrDType::FixedBytes(n) => format!("|S{n}"),
        ZarrDType::FixedString(n) => format!("<U{n}"),
        ZarrDType::VLenString => "object".to_string(),
        _ => nc_tag_numpy_descr(&zarr_dtype_tag(dtype), true)
            .unwrap_or("object")
            .to_string(),
    }
}

fn zarr_fill_to_nc_attr(dtype: &ZarrDType, raw: &[u8]) -> Option<NcAttribute> {
    if raw.is_empty() || raw.len() != dtype.byte_size() || !raw.iter().any(|&b| b != 0) {
        return None;
    }
    let val = match dtype {
        ZarrDType::Bool => {
            NcAttrValue::UBytes(vec![u8::from(raw.first().copied().unwrap_or(0) != 0)])
        }
        ZarrDType::Int8 => NcAttrValue::Bytes(vec![i8::from_le_bytes([*raw.first()?])]),
        ZarrDType::UInt8 => NcAttrValue::UBytes(vec![*raw.first()?]),
        ZarrDType::Int16 => NcAttrValue::Shorts(vec![i16::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::UInt16 => NcAttrValue::UShorts(vec![u16::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::Int32 => NcAttrValue::Ints(vec![i32::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::UInt32 => NcAttrValue::UInts(vec![u32::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::Int64 => NcAttrValue::Int64s(vec![i64::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::UInt64 => NcAttrValue::UInt64s(vec![u64::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::Float32 => NcAttrValue::Floats(vec![f32::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::Float64 => NcAttrValue::Doubles(vec![f64::from_le_bytes(raw.try_into().ok()?)]),
        ZarrDType::FixedBytes(_) | ZarrDType::FixedString(_) | ZarrDType::VLenString => {
            return None
        }
    };
    Some(NcAttribute {
        name: "_FillValue".to_string(),
        value: val,
    })
}

fn py_to_nc_attr_value(obj: &Bound<'_, PyAny>) -> PyResult<NcAttrValue> {
    if obj.hasattr("item")? {
        if let Ok(scalar) = obj.call_method0("item") {
            if !scalar.is(obj) {
                return py_to_nc_attr_value(&scalar);
            }
        }
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(NcAttrValue::UBytes(vec![u8::from(b)]));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(NcAttrValue::Chars(s));
    }
    if obj.is_instance_of::<PyBytes>() {
        return Ok(NcAttrValue::UBytes(obj.extract::<Vec<u8>>()?));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(NcAttrValue::Int64s(vec![i]));
    }
    if let Ok(u) = obj.extract::<u64>() {
        return Ok(NcAttrValue::UInt64s(vec![u]));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(NcAttrValue::Doubles(vec![f]));
    }
    if let Ok(strs) = obj.extract::<Vec<String>>() {
        return Ok(NcAttrValue::Strings(strs));
    }
    if let Ok(ints) = obj.extract::<Vec<i64>>() {
        return Ok(NcAttrValue::Int64s(ints));
    }
    if let Ok(floats) = obj.extract::<Vec<f64>>() {
        return Ok(NcAttrValue::Doubles(floats));
    }
    Err(PyValueError::new_err(format!(
        "unsupported attribute value of type '{}'",
        obj.get_type().name()?
    )))
}

fn py_dict_to_nc_attrs(dict: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<NcAttribute>> {
    let Some(d) = dict else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(d.len());
    for (k, v) in d.iter() {
        let name: String = k.extract()?;
        out.push(NcAttribute {
            name,
            value: py_to_nc_attr_value(&v)?,
        });
    }
    Ok(out)
}

fn codec_spec_to_py<'py>(py: Python<'py>, spec: &CodecSpec) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    match spec {
        CodecSpec::Zlib { level } => {
            d.set_item("name", "zlib")?;
            d.set_item("level", *level)?;
        }
        CodecSpec::Gzip { level } => {
            d.set_item("name", "gzip")?;
            d.set_item("level", *level)?;
        }
        CodecSpec::Zstd { level, checksum } => {
            d.set_item("name", "zstd")?;
            d.set_item("level", *level)?;
            d.set_item("checksum", *checksum)?;
        }
        CodecSpec::Lz4 { acceleration } => {
            d.set_item("name", "lz4")?;
            d.set_item("acceleration", *acceleration)?;
        }
        CodecSpec::Blosc {
            cname,
            clevel,
            shuffle,
            blocksize,
            typesize,
        } => {
            d.set_item("name", "blosc")?;
            d.set_item("cname", cname.as_str())?;
            d.set_item("clevel", *clevel)?;
            d.set_item("shuffle", shuffle.to_v3_str())?;
            d.set_item("blocksize", *blocksize)?;
            d.set_item("typesize", *typesize)?;
        }
        CodecSpec::Shuffle { elementsize } => {
            d.set_item("name", "shuffle")?;
            d.set_item("elementsize", *elementsize)?;
        }
        CodecSpec::Fletcher32 => {
            d.set_item("name", "fletcher32")?;
        }
        CodecSpec::Bytes { endian } => {
            d.set_item("name", "bytes")?;
            d.set_item("endian", endian.as_v3_str())?;
        }
        CodecSpec::VLenUtf8 => {
            d.set_item("name", "vlen-utf8")?;
        }
        CodecSpec::Transpose { order } => {
            d.set_item("name", "transpose")?;
            d.set_item("order", order)?;
        }
        CodecSpec::Crc32c => {
            d.set_item("name", "crc32c")?;
        }
        CodecSpec::Custom { id, .. } => {
            d.set_item("name", id)?;
        }
    }
    Ok(d.unbind())
}

fn parse_codec_dict(d: &Bound<'_, PyDict>) -> PyResult<CodecSpec> {
    let name: String = d
        .get_item("name")?
        .or(d.get_item("id")?)
        .ok_or_else(|| PyValueError::new_err("codec dict missing 'name' or 'id'"))?
        .extract()?;
    match name.trim().to_ascii_lowercase().as_str() {
        "zlib" => {
            let level = d
                .get_item("level")?
                .map(|o| o.extract::<u32>())
                .transpose()?
                .unwrap_or(4);
            Ok(CodecSpec::Zlib { level })
        }
        "gzip" => {
            let level = d
                .get_item("level")?
                .map(|o| o.extract::<u32>())
                .transpose()?
                .unwrap_or(5);
            Ok(CodecSpec::Gzip { level })
        }
        "zstd" => {
            let level = d
                .get_item("level")?
                .map(|o| o.extract::<i32>())
                .transpose()?
                .unwrap_or(3);
            let checksum = d
                .get_item("checksum")?
                .map(|o| o.extract::<bool>())
                .transpose()?
                .unwrap_or(false);
            Ok(CodecSpec::Zstd { level, checksum })
        }
        "lz4" => {
            let acceleration = d
                .get_item("acceleration")?
                .map(|o| o.extract::<i32>())
                .transpose()?
                .unwrap_or(1);
            Ok(CodecSpec::Lz4 { acceleration })
        }
        "blosc" => {
            let cname_raw = d
                .get_item("cname")?
                .map(|o| o.extract::<String>())
                .transpose()?
                .unwrap_or_else(|| "lz4".to_string());
            let cname = BloscCname::parse(&cname_raw).map_err(|e| nczarr_err_to_py(e.into()))?;
            let clevel = d
                .get_item("clevel")?
                .map(|o| o.extract::<u32>())
                .transpose()?
                .unwrap_or(5);
            let shuffle = match d.get_item("shuffle")? {
                None => BloscShuffle::Shuffle,
                Some(o) => {
                    if let Ok(s) = o.extract::<String>() {
                        BloscShuffle::from_v3_str(&s).map_err(|e| nczarr_err_to_py(e.into()))?
                    } else {
                        BloscShuffle::from_v2_int(o.extract::<i64>()?)
                            .map_err(|e| nczarr_err_to_py(e.into()))?
                    }
                }
            };
            let blocksize = d
                .get_item("blocksize")?
                .map(|o| o.extract::<usize>())
                .transpose()?
                .unwrap_or(0);
            let typesize = d
                .get_item("typesize")?
                .map(|o| o.extract::<Option<usize>>())
                .transpose()?
                .flatten();
            Ok(CodecSpec::Blosc {
                cname,
                clevel,
                shuffle,
                blocksize,
                typesize,
            })
        }
        "shuffle" => {
            let elementsize = d
                .get_item("elementsize")?
                .map(|o| o.extract::<usize>())
                .transpose()?
                .ok_or_else(|| PyValueError::new_err("shuffle codec requires 'elementsize'"))?;
            Ok(CodecSpec::Shuffle { elementsize })
        }
        "fletcher32" => Ok(CodecSpec::Fletcher32),
        "crc32c" => Ok(CodecSpec::Crc32c),
        "vlen-utf8" => Ok(CodecSpec::VLenUtf8),
        "bytes" => {
            let endian_raw = d
                .get_item("endian")?
                .map(|o| o.extract::<String>())
                .transpose()?
                .unwrap_or_else(|| "little".to_string());
            Ok(CodecSpec::Bytes {
                endian: Endian::from_v3_str(&endian_raw).map_err(nczarr_err_to_py)?,
            })
        }
        "transpose" => {
            let order: Vec<usize> = d
                .get_item("order")?
                .ok_or_else(|| PyValueError::new_err("transpose codec requires 'order'"))?
                .extract()?;
            Ok(CodecSpec::Transpose { order })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported codec '{other}'"
        ))),
    }
}

fn find_group<'a>(root: &'a NcGroup, group_path: Option<&str>) -> PyResult<&'a NcGroup> {
    let raw = group_path.unwrap_or("").trim_matches('/');
    if raw.is_empty() {
        Ok(root)
    } else {
        root.group(raw)
            .ok_or_else(|| GroupNotFoundError::new_err(format!("group '{raw}' not found")))
    }
}

fn join_group_path(parent: &str, child: &str) -> String {
    let p = parent.trim_matches('/');
    let c = child.trim_matches('/');
    if p.is_empty() {
        format!("/{c}")
    } else if c.is_empty() {
        format!("/{p}")
    } else {
        format!("/{p}/{c}")
    }
}

fn walk_groups<'py>(
    py: Python<'py>,
    group: &NcGroup,
    current_path: &str,
    schema_version: u8,
    build_vars: &dyn Fn(Python<'py>, &NcGroup, &str, u8) -> PyResult<Bound<'py, PyList>>,
    out: &mut Vec<Bound<'py, PyTuple>>,
) -> PyResult<()> {
    let dims = dims_to_py_list(py, &group.dimensions)?;
    let vars = build_vars(py, group, current_path, schema_version)?;
    let attrs = attrs_to_py_dict(py, &group.attributes)?;
    let child_names: Vec<&str> = group.groups.iter().map(|g| g.name.as_str()).collect();
    let children = PyList::new(py, child_names)?;
    out.push(PyTuple::new(
        py,
        [
            current_path.to_string().into_pyobject(py)?.into_any(),
            dims.into_any(),
            vars.into_any(),
            attrs.into_any(),
            children.into_any(),
        ],
    )?);
    for child in &group.groups {
        let child_path = join_group_path(current_path, &child.name);
        walk_groups(py, child, &child_path, schema_version, build_vars, out)?;
    }
    Ok(())
}

/// Shared outer-axis plan bridging Python/xarray index tuples to positive ascending
/// `NcSliceInfo` requests (for NCZarr chunk reads and DAP2/DAP4 server-side pushdown).
enum PostAxisOp {
    Identity,
    Flip,
    Gather(Vec<usize>),
}

fn group_metadata_py<'py>(
    py: Python<'py>,
    root: &NcGroup,
    group_path: Option<&str>,
    schema_version: u8,
    build_vars: &dyn Fn(Python<'py>, &NcGroup, &str, u8) -> PyResult<Bound<'py, PyList>>,
) -> PyResult<Py<PyTuple>> {
    let version = validate_schema_version(schema_version)?;
    let group = find_group(root, group_path)?;
    let dims = dims_to_py_list(py, &group.dimensions)?;
    let vars = build_vars(py, group, group_path.unwrap_or(""), version)?;
    let attrs = attrs_to_py_dict(py, &group.attributes)?;
    let child_names: Vec<&str> = group.groups.iter().map(|g| g.name.as_str()).collect();
    let children = PyList::new(py, child_names)?;
    Ok(PyTuple::new(
        py,
        [
            dims.into_any(),
            vars.into_any(),
            attrs.into_any(),
            children.into_any(),
        ],
    )?
    .unbind())
}

fn walk_groups_metadata_py<'py>(
    py: Python<'py>,
    root: &NcGroup,
    group_path: Option<&str>,
    schema_version: u8,
    build_vars: &dyn Fn(Python<'py>, &NcGroup, &str, u8) -> PyResult<Bound<'py, PyList>>,
) -> PyResult<Py<PyList>> {
    let version = validate_schema_version(schema_version)?;
    let start = find_group(root, group_path)?;
    let start_path = join_group_path("", group_path.unwrap_or(""));
    let mut out = Vec::new();
    walk_groups(py, start, &start_path, version, build_vars, &mut out)?;
    Ok(PyList::new(py, out)?.unbind())
}

struct OuterSlicePlan {
    is_empty: bool,
    server_slice: NcSliceInfo,
    wire_shape: Vec<usize>,
    post_ops: Vec<PostAxisOp>,
    out_shape: Vec<usize>,
}

fn parse_outer_axes_to_plan(
    axes: Vec<Bound<'_, PyAny>>,
    shape: &[u64],
    var_name: &str,
) -> PyResult<OuterSlicePlan> {
    let (parsed, out_shape) = parse_outer_axes(axes, shape, var_name)?;
    let mut selections = Vec::with_capacity(parsed.len());
    let mut wire_shape = Vec::with_capacity(parsed.len());
    let mut post_ops = Vec::with_capacity(parsed.len());
    let mut is_empty = false;

    for sel in parsed {
        match sel {
            AxisSelection::Index(idx) => {
                let idx_u64 =
                    u64::try_from(idx).map_err(|_| PyValueError::new_err("index exceeds u64"))?;
                selections.push(NcSliceInfoElem::Index(idx_u64));
            }
            AxisSelection::Slice {
                start,
                end,
                step,
                reversed,
            } => {
                let count = if end > start {
                    ((end - start - 1) / step) + 1
                } else {
                    0
                };
                if count == 0 {
                    is_empty = true;
                }
                let start_u64 = u64::try_from(start)
                    .map_err(|_| PyValueError::new_err("slice start exceeds u64"))?;
                let end_u64 = u64::try_from(end)
                    .map_err(|_| PyValueError::new_err("slice end exceeds u64"))?;
                let step_u64 = u64::try_from(step)
                    .map_err(|_| PyValueError::new_err("slice step exceeds u64"))?;
                selections.push(NcSliceInfoElem::Slice {
                    start: start_u64,
                    end: end_u64,
                    step: step_u64,
                });
                wire_shape.push(count);
                post_ops.push(if reversed {
                    PostAxisOp::Flip
                } else {
                    PostAxisOp::Identity
                });
            }
            AxisSelection::Indices(norm) => {
                if norm.is_empty() {
                    is_empty = true;
                    selections.push(NcSliceInfoElem::Slice {
                        start: 0,
                        end: 0,
                        step: 1,
                    });
                    wire_shape.push(0);
                    post_ops.push(PostAxisOp::Identity);
                    continue;
                }
                let mut min_i = usize::MAX;
                let mut max_i = 0usize;
                for &idx in &norm {
                    min_i = min_i.min(idx);
                    max_i = max_i.max(idx);
                }
                let span_len = max_i.saturating_sub(min_i).saturating_add(1);
                let rel: Vec<usize> = norm.into_iter().map(|idx| idx - min_i).collect();
                let is_identity =
                    rel.len() == span_len && rel.iter().enumerate().all(|(i, &r)| i == r);
                let start_u64 = u64::try_from(min_i)
                    .map_err(|_| PyValueError::new_err("gather start exceeds u64"))?;
                let end_u64 = u64::try_from(max_i.saturating_add(1))
                    .map_err(|_| PyValueError::new_err("gather end exceeds u64"))?;
                selections.push(NcSliceInfoElem::Slice {
                    start: start_u64,
                    end: end_u64,
                    step: 1,
                });
                wire_shape.push(span_len);
                post_ops.push(if is_identity {
                    PostAxisOp::Identity
                } else {
                    PostAxisOp::Gather(rel)
                });
            }
        }
    }

    Ok(OuterSlicePlan {
        is_empty,
        server_slice: NcSliceInfo { selections },
        wire_shape,
        post_ops,
        out_shape,
    })
}

fn post_ops_need_transform(ops: &[PostAxisOp]) -> bool {
    ops.iter().any(|op| !matches!(op, PostAxisOp::Identity))
}

fn map_post_coord(op: &PostAxisOp, dst_idx: usize, src_len: usize) -> usize {
    match op {
        PostAxisOp::Identity => dst_idx,
        PostAxisOp::Flip => src_len.saturating_sub(1).saturating_sub(dst_idx),
        PostAxisOp::Gather(rel) => rel.get(dst_idx).copied().unwrap_or(0),
    }
}

fn for_each_post_op_coord(
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
    out_elems: usize,
    mut f: impl FnMut(usize, usize) -> PyResult<()>,
) -> PyResult<()> {
    if out_elems == 0 {
        return Ok(());
    }
    let ndim = out_shape.len();
    if wire_shape.len() != ndim || ops.len() != ndim {
        return Err(PyValueError::new_err(format!(
            "post-op rank mismatch: wire={}, ops={}, out={ndim}",
            wire_shape.len(),
            ops.len()
        )));
    }
    let src_strides = row_major_strides_checked(wire_shape)?;
    let mut coords = vec![0usize; ndim];
    for dst_flat in 0..out_elems {
        let mut src_flat = 0usize;
        for d in 0..ndim {
            let s_idx = map_post_coord(&ops[d], coords[d], wire_shape[d]);
            src_flat = s_idx
                .checked_mul(src_strides[d])
                .and_then(|off| src_flat.checked_add(off))
                .ok_or_else(|| PyValueError::new_err("post-op source index overflow"))?;
        }
        f(dst_flat, src_flat)?;
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

fn validate_post_ops_len(
    actual: usize,
    wire_shape: &[usize],
    elem_size: usize,
    ops: &[PostAxisOp],
    out_shape: &[usize],
    is_bytes: bool,
) -> PyResult<Option<usize>> {
    let expected_src_elems = checked_shape_elems(wire_shape)?;
    let expected = if is_bytes {
        expected_src_elems
            .checked_mul(elem_size)
            .ok_or_else(|| PyValueError::new_err("wire byte size overflow"))?
    } else {
        expected_src_elems
    };
    if actual != expected {
        return Err(PyValueError::new_err(if is_bytes {
            format!("wire buffer size mismatch: expected {expected} bytes, got {actual}")
        } else {
            format!("wire element count mismatch: expected {expected}, got {actual}")
        }));
    }
    if !post_ops_need_transform(ops) {
        return Ok(None);
    }
    Ok(Some(checked_shape_elems(out_shape)?))
}

fn apply_post_ops_bytes(
    src: Vec<u8>,
    wire_shape: &[usize],
    elem_size: usize,
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Vec<u8>> {
    let Some(out_elems) =
        validate_post_ops_len(src.len(), wire_shape, elem_size, ops, out_shape, true)?
    else {
        return Ok(src);
    };
    let total_bytes = out_elems
        .checked_mul(elem_size)
        .ok_or_else(|| PyValueError::new_err("output byte size overflow"))?;
    let mut out = vec![0u8; total_bytes];
    for_each_post_op_coord(
        wire_shape,
        ops,
        out_shape,
        out_elems,
        |dst_flat, src_flat| {
            let s_off = src_flat
                .checked_mul(elem_size)
                .ok_or_else(|| PyValueError::new_err("source byte offset overflow"))?;
            let s_end = s_off
                .checked_add(elem_size)
                .ok_or_else(|| PyValueError::new_err("source byte end overflow"))?;
            let d_off = dst_flat
                .checked_mul(elem_size)
                .ok_or_else(|| PyValueError::new_err("destination byte offset overflow"))?;
            let d_end = d_off
                .checked_add(elem_size)
                .ok_or_else(|| PyValueError::new_err("destination byte end overflow"))?;
            let src_sl = src
                .get(s_off..s_end)
                .ok_or_else(|| PyValueError::new_err("wire buffer read out of bounds"))?;
            let dst_sl = out
                .get_mut(d_off..d_end)
                .ok_or_else(|| PyValueError::new_err("output buffer write out of bounds"))?;
            dst_sl.copy_from_slice(src_sl);
            Ok(())
        },
    )?;
    Ok(out)
}

#[inline(never)]
fn apply_post_ops_vec<T: Clone>(
    src: Vec<T>,
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Vec<T>> {
    let Some(out_elems) = validate_post_ops_len(src.len(), wire_shape, 1, ops, out_shape, false)?
    else {
        return Ok(src);
    };
    let mut out = Vec::with_capacity(out_elems);
    for_each_post_op_coord(
        wire_shape,
        ops,
        out_shape,
        out_elems,
        |_dst_flat, src_flat| {
            let val = src
                .get(src_flat)
                .ok_or_else(|| PyValueError::new_err("wire element index out of bounds"))?;
            out.push(val.clone());
            Ok(())
        },
    )?;
    Ok(out)
}

fn format_http_key_url(base_url: &str, key: &str) -> String {
    let without_frag = base_url
        .split_once('#')
        .map_or(base_url, |(before, _)| before);
    let (base, query) = match without_frag.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (without_frag, None),
    };
    let trimmed_key = key.trim_start_matches('/');
    let joined = if trimmed_key.is_empty() {
        base.trim_end_matches('/').to_string()
    } else {
        let encoded = netcdf_dap::signing::encode_uri_path(trimmed_key);
        format!(
            "{}/{}",
            base.trim_end_matches('/'),
            encoded.trim_start_matches('/')
        )
    };
    match query {
        Some(q) if !q.is_empty() => format!("{joined}?{q}"),
        _ => joined,
    }
}

fn is_remote_zarr_store(kind: StoreKind, scheme: &str) -> bool {
    matches!(kind, StoreKind::Http | StoreKind::S3)
        || (kind == StoreKind::Bytes && matches!(scheme, "http" | "https"))
}

fn is_zarr_metadata_key(key: &str) -> bool {
    let leaf = key.rsplit('/').next().unwrap_or(key);
    matches!(
        leaf,
        "zarr.json" | ".zmetadata" | ".zgroup" | ".zarray" | ".zattrs"
    )
}

fn parse_head_content_length(
    key: &str,
    content_length: Option<&str>,
) -> netcdf_nczarr::Result<u64> {
    let raw_len = content_length.ok_or_else(|| {
        netcdf_nczarr::Error::Io(std::io::Error::other(format!(
            "missing Content-Length header for HEAD '{key}'"
        )))
    })?;
    parse_content_length_value(raw_len).ok_or_else(|| {
        netcdf_nczarr::Error::Io(std::io::Error::other(format!(
            "invalid Content-Length header '{raw_len}' for HEAD '{key}'"
        )))
    })
}

fn validate_http_206_range(
    key: &str,
    range: ByteRange,
    content_range: Option<&str>,
    body_len: usize,
) -> netcdf_nczarr::Result<()> {
    let invalid = |msg: String| netcdf_nczarr::Error::Io(std::io::Error::other(msg));
    let cr = content_range.ok_or_else(|| {
        invalid(format!(
            "missing Content-Range header on HTTP 206 for '{key}'"
        ))
    })?;
    let (Some((start_b, end_incl)), total_opt) =
        parse_content_range_header(cr).ok_or_else(|| {
            invalid(format!(
                "invalid Content-Range header '{cr}' on HTTP 206 for '{key}'"
            ))
        })?
    else {
        return Err(invalid(format!(
            "unsatisfied Content-Range header '{cr}' on HTTP 206 for '{key}'"
        )));
    };
    let expected = end_incl
        .checked_sub(start_b)
        .and_then(|d| d.checked_add(1))
        .ok_or_else(|| invalid(format!("Content-Range length overflow '{cr}' for '{key}'")))?;
    let body_len_u64 = u64::try_from(body_len).unwrap_or(u64::MAX);
    if body_len_u64 != expected {
        return Err(invalid(format!(
            "HTTP 206 body length mismatch for '{key}': expected {expected} bytes, got {body_len}"
        )));
    }
    if let Some(total) = total_opt {
        if end_incl >= total {
            return Err(invalid(format!(
                "Content-Range '{cr}' exceeds total length {total} for '{key}'"
            )));
        }
    }
    match range {
        ByteRange::Range {
            start,
            end: Some(end),
        } => {
            let expected_end = match total_opt {
                Some(total) if end > total => total.checked_sub(1),
                _ => end.checked_sub(1),
            }
            .ok_or_else(|| invalid(format!("invalid requested range end for '{key}'")))?;
            if start_b != start || end_incl != expected_end {
                return Err(invalid(format!(
                    "HTTP 206 Content-Range '{cr}' does not match requested bytes={start}-{expected_end} for '{key}'"
                )));
            }
        }
        ByteRange::Range { start, end: None } => {
            if start_b != start {
                return Err(invalid(format!(
                    "HTTP 206 Content-Range '{cr}' start {start_b} does not match requested {start} for '{key}'"
                )));
            }
            if let Some(total) = total_opt {
                if end_incl.checked_add(1) != Some(total) {
                    return Err(invalid(format!(
                        "HTTP 206 Content-Range '{cr}' does not reach EOF {total} for '{key}'"
                    )));
                }
            }
        }
        ByteRange::Suffix(len) => {
            if let Some(total) = total_opt {
                let expected_start = total.saturating_sub(len);
                if start_b != expected_start || end_incl.checked_add(1) != Some(total) {
                    return Err(invalid(format!(
                        "HTTP 206 Content-Range '{cr}' does not match requested suffix bytes=-{len} for '{key}'"
                    )));
                }
            } else if expected > len {
                return Err(invalid(format!(
                    "HTTP 206 Content-Range '{cr}' exceeds requested suffix length {len} for '{key}'"
                )));
            }
        }
    }
    Ok(())
}

/// Direct-only HTTP/1.1 / signed object-store `ObjectStoreAdapter` delegating to
/// `netcdf_dap::DapTransport` + `netcdf_dap::signing` (supports byte-range Zarr v3
/// sharding reads and optional remote PUT/DELETE writes).
struct HttpZarrAdapter {
    base_url: String,
    transport: Arc<dyn DapTransport>,
    timeout: Duration,
    chunk_limits: DapLimits,
    metadata_limits: DapLimits,
    writable: bool,
}

impl HttpZarrAdapter {
    fn key_url(&self, key: &str) -> String {
        format_http_key_url(&self.base_url, key)
    }

    fn limits_for_key(&self, key: &str) -> &DapLimits {
        if is_zarr_metadata_key(key) {
            &self.metadata_limits
        } else {
            &self.chunk_limits
        }
    }
}

impl ObjectStoreAdapter for HttpZarrAdapter {
    fn head(&self, key: &str) -> netcdf_nczarr::Result<Option<u64>> {
        let req = DapRequest::head(self.key_url(key), self.timeout);
        let resp = self
            .transport
            .execute(&req, self.limits_for_key(key))
            .map_err(|e| netcdf_nczarr::Error::Io(std::io::Error::other(e.to_string())))?;
        if resp.status == 404 {
            return Ok(None);
        }
        if !resp.is_success() {
            return Err(netcdf_nczarr::Error::Io(std::io::Error::other(format!(
                "HTTP {} {} for HEAD '{}'",
                resp.status, resp.reason, key
            ))));
        }
        let len = parse_head_content_length(key, resp.header("content-length"))?;
        Ok(Some(len))
    }

    fn get_range(&self, key: &str, range: ByteRange) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        let mut req = DapRequest::get(self.key_url(key), self.timeout);
        match range {
            ByteRange::Range {
                start: 0,
                end: None,
            } => {}
            ByteRange::Range {
                start,
                end: Some(end),
            } => {
                if end <= start {
                    return Ok(Some(Vec::new()));
                }
                req = req.with_header("Range", format!("bytes={start}-{}", end - 1));
            }
            ByteRange::Range { start, end: None } => {
                req = req.with_header("Range", format!("bytes={start}-"));
            }
            ByteRange::Suffix(len) => {
                if len == 0 {
                    return Ok(Some(Vec::new()));
                }
                req = req.with_header("Range", format!("bytes=-{len}"));
            }
        }
        let resp = self
            .transport
            .execute(&req, self.limits_for_key(key))
            .map_err(|e| netcdf_nczarr::Error::Io(std::io::Error::other(e.to_string())))?;
        if resp.status == 404 {
            return Ok(None);
        }
        if resp.status == 206 {
            validate_http_206_range(key, range, resp.header("content-range"), resp.body.len())?;
            return Ok(Some(resp.body));
        }
        if !resp.is_success() {
            return Err(netcdf_nczarr::Error::Io(std::io::Error::other(format!(
                "HTTP {} {} for GET '{}'",
                resp.status, resp.reason, key
            ))));
        }
        // If server returned 200 for a range request, slice locally.
        if !matches!(
            range,
            ByteRange::Range {
                start: 0,
                end: None
            }
        ) {
            let (s, e) = range.resolve(resp.body.len() as u64)?;
            let su = usize::try_from(s)
                .map_err(|_| netcdf_nczarr::Error::InvalidShape("range start overflow".into()))?;
            let eu = usize::try_from(e)
                .map_err(|_| netcdf_nczarr::Error::InvalidShape("range end overflow".into()))?;
            let sliced = resp.body.get(su..eu).ok_or_else(|| {
                netcdf_nczarr::Error::Io(std::io::Error::other(format!(
                    "resolved range {su}..{eu} exceeds HTTP 200 body length {} for '{key}'",
                    resp.body.len()
                )))
            })?;
            return Ok(Some(sliced.to_vec()));
        }
        Ok(Some(resp.body))
    }

    fn put(&self, key: &str, value: &[u8]) -> netcdf_nczarr::Result<()> {
        if !self.writable {
            return Err(netcdf_nczarr::Error::ReadOnlyStore(key.to_string()));
        }
        let req = DapRequest::put(self.key_url(key), value.to_vec(), self.timeout);
        let resp = self
            .transport
            .execute(&req, self.limits_for_key(key))
            .map_err(|e| netcdf_nczarr::Error::Io(std::io::Error::other(e.to_string())))?;
        if !resp.is_success() {
            return Err(netcdf_nczarr::Error::Io(std::io::Error::other(format!(
                "HTTP {} {} for PUT '{}'",
                resp.status, resp.reason, key
            ))));
        }
        Ok(())
    }

    fn delete(&self, key: &str) -> netcdf_nczarr::Result<()> {
        if !self.writable {
            return Err(netcdf_nczarr::Error::ReadOnlyStore(key.to_string()));
        }
        let req = DapRequest::delete(self.key_url(key), self.timeout);
        let resp = self
            .transport
            .execute(&req, &self.metadata_limits)
            .map_err(|e| netcdf_nczarr::Error::Io(std::io::Error::other(e.to_string())))?;
        if resp.is_success() || resp.status == 404 {
            return Ok(());
        }
        Err(netcdf_nczarr::Error::Io(std::io::Error::other(format!(
            "HTTP {} {} for DELETE '{}'",
            resp.status, resp.reason, key
        ))))
    }

    fn list_prefix(&self, _prefix: &str) -> netcdf_nczarr::Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn supports_write(&self) -> bool {
        self.writable
    }
}

fn build_remote_zarr_store(
    target: &str,
    timeout: Duration,
    chunk_limits: DapLimits,
    metadata_limits: DapLimits,
    writable: bool,
    mut http_cfg: HttpClientConfig,
    obj_cfg: &ObjectStoreConfig,
) -> netcdf_nczarr::Result<Arc<dyn ZarrStore>> {
    http_cfg.read_timeout = timeout;
    http_cfg.connect_timeout = timeout.min(Duration::from_secs(10));
    let (base_url, transport): (String, Arc<dyn DapTransport>) = if is_object_store_uri(target) {
        let resolved = resolve_object_store_uri(target, obj_cfg)
            .map_err(|e| netcdf_nczarr::Error::InvalidUri(e.to_string()))?;
        if resolved.parsed.scheme == "https" && http_cfg.tls_connector.is_none() {
            return Err(netcdf_nczarr::Error::InvalidUri(format!(
                "object-store URI '{target}' resolved to https:// which requires a configured TlsConnector"
            )));
        }
        let http = StdHttpTransport::new(http_cfg);
        (
            resolved.url.clone(),
            Arc::new(SigningTransport::new(http, resolved)),
        )
    } else {
        (
            target.to_string(),
            Arc::new(StdHttpTransport::new(http_cfg)),
        )
    };
    let adapter = HttpZarrAdapter {
        base_url,
        transport,
        timeout,
        chunk_limits,
        metadata_limits,
        writable,
    };
    Ok(Arc::new(ObjectStore::new(adapter)))
}

fn build_http_zarr_limits(
    eff_chunk: Option<usize>,
    eff_meta: Option<usize>,
) -> (DapLimits, DapLimits) {
    let base_dap_limits = DapLimits::default();
    let mut chunk_limits = base_dap_limits.clone();
    if let Some(cap) = eff_chunk {
        let cap_u64 = u64::try_from(cap).unwrap_or(u64::MAX);
        chunk_limits.max_response_bytes = chunk_limits.max_response_bytes.min(cap_u64);
        chunk_limits.max_read_bytes = chunk_limits.max_read_bytes.min(cap_u64);
        chunk_limits.max_chunk_bytes = chunk_limits.max_chunk_bytes.min(cap_u64);
    }
    let mut metadata_limits = base_dap_limits;
    if let Some(cap) = eff_meta {
        let cap_u64 = u64::try_from(cap).unwrap_or(u64::MAX);
        metadata_limits.max_response_bytes = metadata_limits.max_response_bytes.min(cap_u64);
        metadata_limits.max_read_bytes = metadata_limits.max_read_bytes.min(cap_u64);
    }
    (chunk_limits, metadata_limits)
}

fn build_codec_limits(
    max_chunk_bytes: Option<usize>,
    max_metadata_bytes: Option<usize>,
    max_zip_entry_bytes: Option<usize>,
    max_zip_entries: Option<usize>,
) -> CodecLimits {
    let mut limits = CodecLimits::default();
    if let Some(v) = max_chunk_bytes {
        limits.max_chunk_bytes = v;
    }
    if let Some(v) = max_metadata_bytes {
        limits.max_metadata_bytes = v;
    }
    if let Some(v) = max_zip_entry_bytes {
        limits.max_zip_entry_bytes = v;
    }
    if let Some(v) = max_zip_entries {
        limits.max_zip_entries = v;
    }
    limits
}

/// Lock-free read handle wrapping `netcdf_nczarr::NczarrDataset`.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct NczarrDatasetHandle {
    dataset: Arc<NczarrDataset>,
    storage_kind: &'static str,
    fs_kind: &'static str,
    num_threads: Option<usize>,
}

fn nczarr_codecs_to_filters<'py>(
    py: Python<'py>,
    codecs: &[CodecSpec],
) -> PyResult<Bound<'py, PyList>> {
    let filters = PyList::empty(py);
    for spec in codecs {
        match spec {
            CodecSpec::Zlib { level } | CodecSpec::Gzip { level } => {
                filters.append(build_filter_dict(py, 1, Some("deflate"), &[*level])?)?;
            }
            CodecSpec::Shuffle { elementsize } => {
                let elem = u32::try_from(*elementsize).unwrap_or(u32::MAX);
                filters.append(build_filter_dict(py, 2, Some("shuffle"), &[elem])?)?;
            }
            CodecSpec::Fletcher32 => {
                filters.append(build_filter_dict(py, 3, Some("fletcher32"), &[])?)?;
            }
            CodecSpec::Zstd { level, .. } => {
                let lvl = u32::try_from((*level).max(0)).unwrap_or(0);
                filters.append(build_filter_dict(py, 32015, Some("zstd"), &[lvl])?)?;
            }
            CodecSpec::Blosc {
                clevel,
                shuffle,
                blocksize,
                typesize,
                ..
            } => {
                let sh = match shuffle {
                    BloscShuffle::NoShuffle => 0u32,
                    BloscShuffle::Shuffle | BloscShuffle::Auto => 1u32,
                    BloscShuffle::BitShuffle => 2u32,
                };
                let ts = u32::try_from(typesize.unwrap_or(0)).unwrap_or(0);
                let bs = u32::try_from(*blocksize).unwrap_or(0);
                filters.append(build_filter_dict(
                    py,
                    32001,
                    Some("blosc"),
                    &[2, 1, ts, bs, *clevel, sh],
                )?)?;
            }
            CodecSpec::Bytes { .. }
            | CodecSpec::VLenUtf8
            | CodecSpec::Lz4 { .. }
            | CodecSpec::Transpose { .. }
            | CodecSpec::Crc32c
            | CodecSpec::Custom { .. } => {}
        }
    }
    Ok(filters)
}

impl NczarrDatasetHandle {
    fn build_var_list<'py>(
        &self,
        py: Python<'py>,
        group: &NcGroup,
        group_path: &str,
        schema_version: u8,
    ) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for var in &group.variables {
            let full_path = qualify_var_path(group_path, &var.name);
            let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
            let shape: Vec<u64> = var.shape();
            let attrs = attrs_to_py_dict(py, &var.attributes)?;
            let mut dtype_tag = nc_type_str(&var.dtype).to_string();
            let mut chunk_shape: Option<Vec<u64>> = var.chunk_shape().map(|c| c.to_vec());
            let array_meta = self.dataset.array_metadata(&full_path);
            if let Some(meta) = array_meta {
                dtype_tag = zarr_dtype_tag(&meta.dtype);
                chunk_shape = if meta.is_scalar {
                    None
                } else {
                    Some(meta.chunk_shape.clone())
                };
                if !attrs.contains("_FillValue")? {
                    if let Some(fill_attr) = zarr_fill_to_nc_attr(&meta.dtype, &meta.fill_value) {
                        let tmp = attrs_to_py_dict(py, &[fill_attr])?;
                        if let Some(fv) = tmp.get_item("_FillValue")? {
                            attrs.set_item("_FillValue", fv)?;
                        }
                    }
                }
            }
            if schema_version == 2 {
                let (layout, chunks, filters, byte_order, no_fill) = match array_meta {
                    Some(meta) => {
                        let is_chunked = !meta.is_scalar && !meta.chunk_shape.is_empty();
                        let layout = if is_chunked { "chunked" } else { "contiguous" };
                        let chunks = is_chunked.then_some(meta.chunk_shape.as_slice());
                        let filters = nczarr_codecs_to_filters(py, &meta.codecs)?;
                        (
                            layout,
                            chunks,
                            filters,
                            Some(meta.endian.as_v3_str()),
                            meta.fill_value.is_empty(),
                        )
                    }
                    None => {
                        let layout = if chunk_shape.is_some() {
                            "chunked"
                        } else {
                            "contiguous"
                        };
                        (
                            layout,
                            chunk_shape.as_deref(),
                            PyList::empty(py),
                            None,
                            false,
                        )
                    }
                };
                let storage =
                    build_storage_meta_dict(py, layout, chunks, filters, byte_order, no_fill)?;
                items.append(build_v2_var_dict(
                    py, &var.name, &dim_names, &shape, &dtype_tag, attrs, storage,
                )?)?;
            } else {
                let chunk_obj: Py<PyAny> = match chunk_shape {
                    Some(cs) => PyList::new(py, cs)?.into_any().unbind(),
                    None => py.None(),
                };
                items.append(PyTuple::new(
                    py,
                    [
                        var.name.clone().into_pyobject(py)?.into_any(),
                        PyList::new(py, dim_names)?.into_any(),
                        PyList::new(py, shape)?.into_any(),
                        dtype_tag.into_pyobject(py)?.into_any(),
                        attrs.into_any(),
                        chunk_obj.into_bound(py),
                    ],
                )?)?;
            }
        }
        Ok(items)
    }

    fn finish_payload<'py>(
        py: Python<'py>,
        payload: ZarrReadPayload,
        dtype: &ZarrDType,
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        match payload {
            ZarrReadPayload::Strings(vals) => Self::finish_strings(py, vals, out_shape),
            ZarrReadPayload::Bytes(raw) => Self::finish_bytes(py, raw, dtype, out_shape),
        }
    }

    fn finish_strings<'py>(
        py: Python<'py>,
        vals: Vec<String>,
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        if out_shape.contains(&0) {
            return empty_object_array_py(py, out_shape);
        }
        let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(out_shape), vals)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
    }

    fn finish_bytes<'py>(
        py: Python<'py>,
        raw: Vec<u8>,
        dtype: &ZarrDType,
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        let descr = zarr_dtype_numpy_descr(dtype);
        if descr == "object" {
            return empty_object_array_py(py, out_shape);
        }
        bytes_to_numpy_array(
            py,
            &raw,
            descr.into_pyobject(py)?.into_any().unbind(),
            out_shape,
        )
    }
}

#[pymethods]
impl NczarrDatasetHandle {
    #[staticmethod]
    #[pyo3(signature = (
        uri,
        *,
        try_consolidated=true,
        max_chunk_bytes=None,
        max_metadata_bytes=None,
        max_zip_entry_bytes=None,
        max_zip_entries=None,
        num_threads=None,
        timeout_s=30.0,
        security=None,
        storage_options=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards NCZarr/Zarr open, safety limit, thread, and HTTP timeout options"
    )]
    fn open_uri(
        py: Python<'_>,
        uri: &str,
        try_consolidated: bool,
        max_chunk_bytes: Option<usize>,
        max_metadata_bytes: Option<usize>,
        max_zip_entry_bytes: Option<usize>,
        max_zip_entries: Option<usize>,
        num_threads: Option<usize>,
        timeout_s: f64,
        security: Option<&Bound<'_, PyAny>>,
        storage_options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let timeout = validate_duration("timeout_s", timeout_s, false)?;
        let parsed_security = crate::security::parse_security_arg(security)?;
        let parsed_remote =
            crate::remote::parse_http_and_object_store_config(None, storage_options)?;
        let http_range_cfg = parsed_remote.http;
        let obj_cfg = parsed_remote.object_store;
        let (eff_chunk, eff_meta, eff_zip_entry) = crate::security::merge_nczarr_limits(
            parsed_security,
            max_chunk_bytes,
            max_metadata_bytes,
            max_zip_entry_bytes,
        );
        let limits = build_codec_limits(eff_chunk, eff_meta, eff_zip_entry, max_zip_entries);
        let parsed = parse_nczarr_uri(uri).map_err(nczarr_err_to_py)?;
        let is_remote_backend = is_remote_zarr_store(parsed.store_kind, parsed.scheme.as_str());
        let (storage_kind, fs_kind) = if is_remote_backend {
            let sk = if parsed.store_kind == StoreKind::S3 {
                "s3"
            } else {
                "http"
            };
            (sk, "remote")
        } else {
            match parsed.store_kind {
                StoreKind::File => ("directory", "local"),
                StoreKind::Zip => ("zip", "local"),
                StoreKind::Http => ("http", "remote"),
                StoreKind::S3 => ("s3", "remote"),
                StoreKind::Bytes => ("bytes", "memory"),
            }
        };
        let uri_owned = uri.to_string();
        let target_owned = parsed.target.clone();
        let opts = OpenOptions {
            try_consolidated,
            limits,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let (chunk_limits, metadata_limits) = build_http_zarr_limits(eff_chunk, eff_meta);
        let ds = detach_serial(py, move || {
            if is_remote_backend {
                let store = build_remote_zarr_store(
                    &target_owned,
                    timeout,
                    chunk_limits,
                    metadata_limits,
                    false,
                    http_range_cfg.http,
                    &obj_cfg,
                )?;
                NczarrDataset::open(store, opts)
            } else {
                NczarrDataset::open_uri(&uri_owned, opts)
            }
        })
        .map_err(nczarr_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(ds),
            storage_kind,
            fs_kind,
            num_threads: checked_threads,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        try_consolidated=true,
        max_chunk_bytes=None,
        max_metadata_bytes=None,
        num_threads=None,
        security=None,
    ))]
    fn open_directory(
        py: Python<'_>,
        path: &str,
        try_consolidated: bool,
        max_chunk_bytes: Option<usize>,
        max_metadata_bytes: Option<usize>,
        num_threads: Option<usize>,
        security: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let parsed_security = crate::security::parse_security_arg(security)?;
        let (eff_chunk, eff_meta, _eff_zip_entry) = crate::security::merge_nczarr_limits(
            parsed_security,
            max_chunk_bytes,
            max_metadata_bytes,
            None,
        );
        let limits = build_codec_limits(eff_chunk, eff_meta, None, None);
        let path_owned = path.to_string();
        let opts = OpenOptions {
            try_consolidated,
            limits,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let ds = detach_serial(py, move || {
            let store = DirectoryStore::open(&path_owned)?;
            NczarrDataset::open(Arc::new(store), opts)
        })
        .map_err(nczarr_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(ds),
            storage_kind: "directory",
            fs_kind: "local",
            num_threads: checked_threads,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        try_consolidated=true,
        max_chunk_bytes=None,
        max_metadata_bytes=None,
        max_zip_entry_bytes=None,
        max_zip_entries=None,
        num_threads=None,
        security=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ZipStore resource limits and OpenOptions"
    )]
    fn open_zip(
        py: Python<'_>,
        path: &str,
        try_consolidated: bool,
        max_chunk_bytes: Option<usize>,
        max_metadata_bytes: Option<usize>,
        max_zip_entry_bytes: Option<usize>,
        max_zip_entries: Option<usize>,
        num_threads: Option<usize>,
        security: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let parsed_security = crate::security::parse_security_arg(security)?;
        let (eff_chunk, eff_meta, eff_zip_entry) = crate::security::merge_nczarr_limits(
            parsed_security,
            max_chunk_bytes,
            max_metadata_bytes,
            max_zip_entry_bytes,
        );
        let limits = build_codec_limits(eff_chunk, eff_meta, eff_zip_entry, max_zip_entries);
        let path_owned = path.to_string();
        let opts = OpenOptions {
            try_consolidated,
            limits,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let ds = detach_serial(py, move || {
            let store = ZipStore::open_with_limits(&path_owned, limits)?;
            NczarrDataset::open(Arc::new(store), opts)
        })
        .map_err(nczarr_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(ds),
            storage_kind: "zip",
            fs_kind: "local",
            num_threads: checked_threads,
        })
    }

    #[getter]
    fn format(&self) -> &'static str {
        zarr_format_str(self.dataset.format())
    }

    #[getter]
    fn storage_mode(&self) -> &'static str {
        self.storage_kind
    }

    #[getter]
    fn resolved_storage_mode(&self) -> &'static str {
        self.storage_kind
    }

    #[getter]
    fn filesystem_kind(&self) -> &'static str {
        self.fs_kind
    }

    #[getter]
    fn storage_medium(&self) -> &'static str {
        "unknown"
    }

    #[getter]
    fn file_locking(&self) -> &'static str {
        "none"
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn group_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyTuple>> {
        group_metadata_py(
            py,
            self.dataset.root_group(),
            group_path,
            schema_version,
            &|p, g, gp, sv| self.build_var_list(p, g, gp, sv),
        )
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn walk_groups_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyList>> {
        walk_groups_metadata_py(
            py,
            self.dataset.root_group(),
            group_path,
            schema_version,
            &|p, g, gp, sv| self.build_var_list(p, g, gp, sv),
        )
    }

    #[pyo3(signature = (var_path))]
    fn array_metadata<'py>(&self, py: Python<'py>, var_path: &str) -> PyResult<Py<PyDict>> {
        let meta = self.dataset.array_metadata(var_path).ok_or_else(|| {
            DatasetNotFoundError::new_err(format!("variable '{var_path}' not found"))
        })?;
        let d = PyDict::new(py);
        d.set_item("path", &meta.path)?;
        d.set_item("format", zarr_format_str(meta.format))?;
        d.set_item("shape", &meta.shape)?;
        d.set_item("chunk_shape", &meta.chunk_shape)?;
        d.set_item("dtype", zarr_dtype_tag(&meta.dtype))?;
        d.set_item("endian", meta.endian.as_v3_str())?;
        d.set_item("dim_names", &meta.dim_names)?;
        d.set_item("is_scalar", meta.is_scalar)?;
        let codecs = PyList::empty(py);
        for c in &meta.codecs {
            codecs.append(codec_spec_to_py(py, c)?)?;
        }
        d.set_item("codecs", codecs)?;
        if let Some(sh) = &meta.sharding {
            let sd = PyDict::new(py);
            sd.set_item("chunk_shape", &sh.chunk_shape)?;
            sd.set_item(
                "index_location",
                match sh.index_location {
                    IndexLocation::Start => "start",
                    IndexLocation::End => "end",
                },
            )?;
            d.set_item("sharding", sd)?;
        } else {
            d.set_item("sharding", py.None())?;
        }
        d.set_item("attrs", attrs_to_py_dict(py, &meta.attributes)?)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_filters<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self.dataset.array_metadata(&full_path).ok_or_else(|| {
            DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
        })?;
        let out = PyList::empty(py);
        for c in &meta.codecs {
            out.append(codec_spec_to_py(py, c)?)?;
        }
        Ok(out.unbind())
    }

    #[pyo3(signature = (var_path, chunk_coords))]
    fn read_chunk<'py>(
        &self,
        py: Python<'py>,
        var_path: &str,
        chunk_coords: Vec<u64>,
    ) -> PyResult<Py<PyAny>> {
        let meta = self
            .dataset
            .array_metadata(var_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{var_path}' not found"))
            })?
            .clone();
        let out_shape: Vec<usize> = if let Some(sh) = &meta.sharding {
            sh.chunk_shape
                .iter()
                .map(|&d| usize::try_from(d))
                .collect::<Result<_, _>>()
                .map_err(|_| PyValueError::new_err("chunk dimension exceeds usize"))?
        } else {
            meta.chunk_shape
                .iter()
                .map(|&d| usize::try_from(d))
                .collect::<Result<_, _>>()
                .map_err(|_| PyValueError::new_err("chunk dimension exceeds usize"))?
        };
        let ds_cloned = Arc::clone(&self.dataset);
        let path_owned = var_path.to_string();
        let is_vlen = meta.dtype == ZarrDType::VLenString;
        let payload = detach_serial(py, move || {
            if is_vlen {
                ds_cloned
                    .read_chunk_strings(&path_owned, &chunk_coords)
                    .map(ZarrReadPayload::Strings)
            } else {
                ds_cloned
                    .read_chunk_bytes(&path_owned, &chunk_coords)
                    .map(ZarrReadPayload::Bytes)
            }
        })
        .map_err(nczarr_err_to_py)?;
        Self::finish_payload(py, payload, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let _ = decode_complex;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self
            .dataset
            .array_metadata(&full_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
            })?
            .clone();
        let out_shape: Vec<usize> = if meta.is_scalar {
            Vec::new()
        } else {
            meta.shape
                .iter()
                .map(|&d| usize::try_from(d))
                .collect::<Result<_, _>>()
                .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?
        };
        let ds_cloned = Arc::clone(&self.dataset);
        let is_vlen = meta.dtype == ZarrDType::VLenString;
        let payload = detach_scoped(py, self.num_threads, move || {
            if is_vlen {
                ds_cloned
                    .read_variable_strings(&full_path)
                    .map(ZarrReadPayload::Strings)
            } else {
                ds_cloned
                    .read_variable_bytes(&full_path)
                    .map(ZarrReadPayload::Bytes)
            }
        })
        .map_err(nczarr_err_to_py)?;
        Self::finish_payload(py, payload, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, selections, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self
            .dataset
            .array_metadata(&full_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
            })?
            .clone();
        if meta.is_scalar {
            if !selections.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "selection rank {} does not match variable '{}' rank 0",
                    selections.len(),
                    full_path
                )));
            }
            return self.read_variable(
                py,
                name,
                group_path,
                decode_complex,
                compound_mode,
                enum_mode,
            );
        }
        let (slice_info, out_shape) = parse_selections(selections, &meta.shape, &full_path)?;
        let ds_cloned = Arc::clone(&self.dataset);
        let is_vlen = meta.dtype == ZarrDType::VLenString;
        let payload = detach_scoped(py, self.num_threads, move || {
            if is_vlen {
                ds_cloned
                    .read_variable_slice_strings(&full_path, &slice_info)
                    .map(ZarrReadPayload::Strings)
            } else {
                ds_cloned
                    .read_variable_slice_bytes(&full_path, &slice_info)
                    .map(ZarrReadPayload::Bytes)
            }
        })
        .map_err(nczarr_err_to_py)?;
        Self::finish_payload(py, payload, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, axes, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_outer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self
            .dataset
            .array_metadata(&full_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
            })?
            .clone();
        if meta.is_scalar {
            if !axes.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "selection rank {} does not match variable '{}' rank 0",
                    axes.len(),
                    full_path
                )));
            }
            return self.read_variable(
                py,
                name,
                group_path,
                decode_complex,
                compound_mode,
                enum_mode,
            );
        }
        let plan = parse_outer_axes_to_plan(axes, &meta.shape, &full_path)?;
        if plan.is_empty {
            return Self::finish_bytes(py, Vec::new(), &meta.dtype, &plan.out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let slice_info = plan.server_slice;
        let is_vlen = meta.dtype == ZarrDType::VLenString;
        let payload = detach_scoped(py, self.num_threads, move || {
            if is_vlen {
                ds_cloned
                    .read_variable_slice_strings(&full_path, &slice_info)
                    .map(ZarrReadPayload::Strings)
            } else {
                ds_cloned
                    .read_variable_slice_bytes(&full_path, &slice_info)
                    .map(ZarrReadPayload::Bytes)
            }
        })
        .map_err(nczarr_err_to_py)?;
        let transformed = match payload {
            ZarrReadPayload::Strings(vals) => ZarrReadPayload::Strings(apply_post_ops_vec(
                vals,
                &plan.wire_shape,
                &plan.post_ops,
                &plan.out_shape,
            )?),
            ZarrReadPayload::Bytes(raw) => ZarrReadPayload::Bytes(apply_post_ops_bytes(
                raw,
                &plan.wire_shape,
                meta.dtype.byte_size(),
                &plan.post_ops,
                &plan.out_shape,
            )?),
        };
        Self::finish_payload(py, transformed, &meta.dtype, &plan.out_shape)
    }
}

enum ZarrReadPayload {
    Bytes(Vec<u8>),
    Strings(Vec<String>),
}

enum WriterState {
    Ready(NczarrWriter),
    Busy,
    Finished,
}

/// Stateful writer handle wrapping `netcdf_nczarr::NczarrWriter` (directory or `.zip`).
#[pyclass(module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct NczarrWriterHandle {
    writer: Mutex<WriterState>,
    zip_target: Option<(String, ZipCompression, Arc<MemoryStore>)>,
    num_threads: Option<usize>,
}

impl NczarrWriterHandle {
    fn with_writer_detached<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut NczarrWriter) -> netcdf_nczarr::Result<R> + Send,
    ) -> PyResult<R> {
        detach_serial(py, || {
            let mut guard = self
                .writer
                .lock()
                .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
            match &mut *guard {
                WriterState::Ready(writer) => f(writer).map_err(nczarr_err_to_py),
                WriterState::Busy => Err(PyRuntimeError::new_err(
                    "NczarrWriterHandle is busy with a concurrent write",
                )),
                WriterState::Finished => Err(PyRuntimeError::new_err(
                    "NczarrWriterHandle is already finished",
                )),
            }
        })
    }

    fn with_exclusive_writer_detached(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut NczarrWriter) -> netcdf_nczarr::Result<()> + Send,
    ) -> PyResult<()> {
        let mut writer = self.take_writer(WriterState::Busy)?;
        let (res, writer) = detach_scoped(py, self.num_threads, move || {
            let r = f(&mut writer);
            (r, writer)
        });
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
        *guard = WriterState::Ready(writer);
        drop(guard);
        res.map_err(nczarr_err_to_py)
    }

    fn take_writer(&self, next: WriterState) -> PyResult<NczarrWriter> {
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
        match std::mem::replace(&mut *guard, next) {
            WriterState::Ready(w) => Ok(w),
            WriterState::Busy => {
                *guard = WriterState::Busy;
                Err(PyRuntimeError::new_err(
                    "NczarrWriterHandle is busy with a concurrent write",
                ))
            }
            WriterState::Finished => {
                *guard = WriterState::Finished;
                Err(PyRuntimeError::new_err(
                    "NczarrWriterHandle is already finished",
                ))
            }
        }
    }
}

#[pymethods]
impl NczarrWriterHandle {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        format="nczarr_v2",
        consolidate=true,
        separator='.',
        zip_compression="store",
        timeout_s=30.0,
        storage_options=None,
        num_threads=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "supports local directory, zip, and remote HTTP/object-store Zarr writers"
    )]
    fn create(
        py: Python<'_>,
        path: &str,
        format: &str,
        consolidate: bool,
        separator: char,
        zip_compression: &str,
        timeout_s: f64,
        storage_options: Option<&Bound<'_, PyAny>>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let zfmt = parse_zarr_format(format)?;
        if separator != '.' && separator != '/' {
            return Err(PyValueError::new_err("separator must be '.' or '/'"));
        }
        let timeout = validate_duration("timeout_s", timeout_s, false)?;
        let parsed_remote =
            crate::remote::parse_http_and_object_store_config(None, storage_options)?;
        let http_range_cfg = parsed_remote.http;
        let obj_cfg = parsed_remote.object_store;
        let parsed = parse_nczarr_uri(path).map_err(nczarr_err_to_py)?;
        let comp = match zip_compression.trim().to_ascii_lowercase().as_str() {
            "store" | "none" => ZipCompression::Store,
            "deflate" => ZipCompression::Deflate(6),
            s if s.starts_with("deflate:") => {
                let lvl = s
                    .get(8..)
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "invalid zip_compression '{zip_compression}'"
                        ))
                    })?;
                if lvl > 9 {
                    return Err(PyValueError::new_err(format!(
                        "invalid zip_compression '{zip_compression}'; deflate level must be in 0..=9"
                    )));
                }
                ZipCompression::Deflate(lvl)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported zip_compression '{other}'; expected 'store' or 'deflate[:level]'"
                )));
            }
        };
        let target = parsed.target;
        let kind = parsed.store_kind;
        let scheme = parsed.scheme;
        let opts = WriteOptions {
            consolidate,
            separator,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let (chunk_limits, metadata_limits) = build_http_zarr_limits(None, None);
        let (writer, zip_target) = detach_serial(
            py,
            move || -> netcdf_nczarr::Result<(
                NczarrWriter,
                Option<(String, ZipCompression, Arc<MemoryStore>)>,
            )> {
                    match kind {
                        StoreKind::File => {
                            let store = Arc::new(DirectoryStore::create(&target)?);
                            Ok((NczarrWriter::new(store, zfmt, opts)?, None))
                        }
                        StoreKind::Zip => {
                            let mem = Arc::new(MemoryStore::new());
                            let store: Arc<dyn ZarrStore> = Arc::clone(&mem) as Arc<dyn ZarrStore>;
                            Ok((
                                NczarrWriter::new(store, zfmt, opts)?,
                                Some((target, comp, mem)),
                            ))
                        }
                        kind if is_remote_zarr_store(kind, scheme.as_str()) => {
                            let store = build_remote_zarr_store(
                                &target,
                                timeout,
                                chunk_limits,
                                metadata_limits,
                                true,
                                http_range_cfg.http,
                                &obj_cfg,
                            )?;
                            Ok((NczarrWriter::new(store, zfmt, opts)?, None))
                        }
                        other => Err(netcdf_nczarr::Error::InvalidUri(format!(
                            "unsupported writer target store kind {other:?}"
                        ))),
                    }
                },
            )
            .map_err(nczarr_err_to_py)?;
        Ok(Self {
            writer: Mutex::new(WriterState::Ready(writer)),
            zip_target,
            num_threads: checked_threads,
        })
    }

    fn create_group(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        self.with_writer_detached(py, |w| w.create_group(path))
    }

    #[pyo3(signature = (group_path, name, size, is_unlimited=false))]
    fn define_dimension(
        &self,
        py: Python<'_>,
        group_path: &str,
        name: &str,
        size: u64,
        is_unlimited: bool,
    ) -> PyResult<()> {
        self.with_writer_detached(py, |w| {
            w.define_dimension(group_path, name, size, is_unlimited)
        })
    }

    fn resize_dimension(
        &self,
        py: Python<'_>,
        group_path: &str,
        dim_name: &str,
        new_size: u64,
    ) -> PyResult<()> {
        self.with_writer_detached(py, |w| w.resize_dimension(group_path, dim_name, new_size))
    }

    fn set_group_attribute(
        &self,
        py: Python<'_>,
        group_path: &str,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = NcAttribute {
            name: name.to_string(),
            value: py_to_nc_attr_value(value)?,
        };
        self.with_writer_detached(py, move |w| w.set_group_attribute(group_path, attr))
    }

    #[pyo3(signature = (
        group_path,
        name,
        dtype,
        dim_names,
        *,
        chunk_shape=None,
        fill_value=None,
        codecs=None,
        shard_shape=None,
        shard_index_location="end",
        is_scalar=false,
        attrs=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors VariableSpec fields for NCZarr/Zarr v2/v3 creation"
    )]
    fn define_variable(
        &self,
        py: Python<'_>,
        group_path: &str,
        name: &str,
        dtype: &str,
        dim_names: Vec<String>,
        chunk_shape: Option<Vec<u64>>,
        fill_value: Option<Vec<u8>>,
        codecs: Option<Vec<Bound<'_, PyDict>>>,
        shard_shape: Option<Vec<u64>>,
        shard_index_location: &str,
        is_scalar: bool,
        attrs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<String> {
        let (zdt, endian) = parse_zarr_dtype(dtype)?;
        let mut parsed_codecs = Vec::new();
        if let Some(list) = codecs {
            for item in &list {
                parsed_codecs.push(parse_codec_dict(item)?);
            }
        }
        let (effective_chunks, sharding) = if let Some(outer) = shard_shape {
            let inner = chunk_shape.unwrap_or_else(|| outer.clone());
            let loc = match shard_index_location.trim().to_ascii_lowercase().as_str() {
                "start" => IndexLocation::Start,
                "end" => IndexLocation::End,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "invalid shard_index_location '{other}'; expected 'start' or 'end'"
                    )));
                }
            };
            let cfg = ShardingConfig {
                chunk_shape: inner,
                codecs: std::mem::take(&mut parsed_codecs),
                index_codecs: vec![
                    CodecSpec::Bytes {
                        endian: Endian::Little,
                    },
                    CodecSpec::Crc32c,
                ],
                index_location: loc,
            };
            (outer, Some(cfg))
        } else {
            (chunk_shape.unwrap_or_default(), None)
        };
        let mut spec = VariableSpec::new(name, zdt, dim_names, effective_chunks);
        spec.endian = endian;
        if let Some(fv) = fill_value {
            spec.fill_value = Some(fv);
        }
        spec.codecs = parsed_codecs;
        spec.sharding = sharding;
        spec.is_scalar = is_scalar;
        spec.attributes = py_dict_to_nc_attrs(attrs.as_ref())?;
        self.with_writer_detached(py, move |w| w.define_variable(group_path, spec))
    }

    fn write_variable(&self, py: Python<'_>, var_path: &str, data: Vec<u8>) -> PyResult<()> {
        let path_owned = var_path.to_string();
        self.with_exclusive_writer_detached(py, move |w| w.write_variable_bytes(&path_owned, &data))
    }

    fn write_variable_strings(
        &self,
        py: Python<'_>,
        var_path: &str,
        data: Vec<String>,
    ) -> PyResult<()> {
        let path_owned = var_path.to_string();
        self.with_exclusive_writer_detached(py, move |w| {
            w.write_variable_strings(&path_owned, &data)
        })
    }

    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        let writer = self.take_writer(WriterState::Finished)?;
        let zip_opt = self.zip_target.clone();
        detach_serial(py, move || -> netcdf_nczarr::Result<()> {
            writer.finish()?;
            if let Some((zip_path, comp, mem)) = zip_opt {
                write_zip_atomic(&zip_path, comp, &mem)?;
            }
            Ok(())
        })
        .map_err(nczarr_err_to_py)
    }
}

fn dap_raw_bytes_to_py<'py>(
    py: Python<'py>,
    raw: Vec<u8>,
    tag: &str,
    elem_size: usize,
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let transformed = apply_post_ops_bytes(raw, wire_shape, elem_size, ops, out_shape)?;
    let descr = nc_tag_numpy_descr(tag, false)
        .ok_or_else(|| PyValueError::new_err(format!("unsupported DAP numeric tag '{tag}'")))?;
    bytes_to_numpy_array(
        py,
        &transformed,
        descr.into_pyobject(py)?.into_any().unbind(),
        out_shape,
    )
}

fn dap_data_to_py<'py>(
    py: Python<'py>,
    data: DapData,
    kind: &DapVarKind,
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    macro_rules! num_bytes {
        ($v:expr, $tag:expr, $sz:expr) => {{
            let mut raw = Vec::with_capacity($v.len().saturating_mul($sz));
            for x in $v {
                raw.extend_from_slice(&x.to_ne_bytes());
            }
            dap_raw_bytes_to_py(py, raw, $tag, $sz, wire_shape, ops, out_shape)
        }};
    }
    match data {
        DapData::Grid { array, .. } => {
            let inner_kind = match kind {
                DapVarKind::Grid { array: arr_var, .. } => &arr_var.kind,
                other => other,
            };
            dap_data_to_py(py, *array, inner_kind, wire_shape, ops, out_shape)
        }
        DapData::Enum { values, .. } => {
            dap_data_to_py(py, *values, kind, wire_shape, ops, out_shape)
        }
        DapData::Int8(v) => num_bytes!(v, "i1", 1),
        DapData::UInt8(v) => dap_raw_bytes_to_py(py, v, "u1", 1, wire_shape, ops, out_shape),
        DapData::Int16(v) => num_bytes!(v, "i2", 2),
        DapData::UInt16(v) => num_bytes!(v, "u2", 2),
        DapData::Int32(v) => num_bytes!(v, "i4", 4),
        DapData::UInt32(v) => num_bytes!(v, "u4", 4),
        DapData::Int64(v) => num_bytes!(v, "i8", 8),
        DapData::UInt64(v) => num_bytes!(v, "u8", 8),
        DapData::Float32(v) => num_bytes!(v, "f4", 4),
        DapData::Float64(v) => num_bytes!(v, "f8", 8),
        DapData::Strings(v) => {
            if out_shape.contains(&0) {
                return empty_object_array_py(py, out_shape);
            }
            let vals = apply_post_ops_vec(v, wire_shape, ops, out_shape)?;
            let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(out_shape), vals)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
        }
        DapData::Opaque(v) => {
            if out_shape.contains(&0) {
                return empty_object_array_py(py, out_shape);
            }
            let vals = apply_post_ops_vec(v, wire_shape, ops, out_shape)?;
            let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(out_shape), vals)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            array_to_object_py(py, &arr, |b| Ok(PyBytes::new(py, b).into_any().unbind()))
        }
        DapData::Structure(_) | DapData::Sequence(_) => Err(UnsupportedEncodingError::new_err(
            "DAP Structure/Sequence conversion to ndarray is not implemented yet",
        )),
    }
}

fn dap_var_empty_array<'py>(
    py: Python<'py>,
    kind: &DapVarKind,
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let nc_type = match kind {
        DapVarKind::Primitive(p) => p.to_nc_type(),
        DapVarKind::Enum { base_type, .. } => base_type.to_nc_type(),
        DapVarKind::Grid { array, .. } => match &array.kind {
            DapVarKind::Primitive(p) => p.to_nc_type(),
            _ => NcType::String,
        },
        _ => NcType::String,
    };
    let Some(descr) = nc_tag_numpy_descr(nc_type_str(&nc_type), false) else {
        return empty_object_array_py(py, out_shape);
    };
    bytes_to_numpy_array(
        py,
        &[],
        descr.into_pyobject(py)?.into_any().unbind(),
        out_shape,
    )
}

fn dap_array_to_py<'py>(
    py: Python<'py>,
    arr: DapArray,
    kind: &DapVarKind,
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let wire_shape: Vec<usize> = arr
        .shape
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("DAP array dimension exceeds usize"))?;
    dap_data_to_py(py, arr.data, kind, &wire_shape, ops, out_shape)
}

fn normalize_dap_dim_names(group: &mut NcGroup) {
    let strip = |name: &mut String| {
        if let Some(rest) = name.strip_prefix('/') {
            if !rest.is_empty() && !rest.contains('/') {
                *name = rest.to_string();
            }
        }
    };
    for dim in &mut group.dimensions {
        strip(&mut dim.name);
    }
    for var in &mut group.variables {
        for dim in &mut var.dimensions {
            strip(&mut dim.name);
        }
    }
    for child in &mut group.groups {
        normalize_dap_dim_names(child);
    }
}

/// Lock-free lazy remote DAP2/DAP4 dataset handle wrapping `netcdf_dap::DapDataset`.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct DapDatasetHandle {
    dataset: Arc<DapDataset<StdHttpTransport>>,
    root_group: NcGroup,
}

impl DapDatasetHandle {
    fn build_var_list<'py>(
        py: Python<'py>,
        group: &NcGroup,
        _group_path: &str,
        schema_version: u8,
    ) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for var in &group.variables {
            if schema_version == 2 {
                let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
                let storage = build_storage_meta_dict(
                    py,
                    "contiguous",
                    None,
                    PyList::empty(py),
                    None,
                    false,
                )?;
                items.append(build_v2_var_dict(
                    py,
                    &var.name,
                    &dim_names,
                    &var.shape(),
                    nc_type_str(&var.dtype),
                    attrs_to_py_dict(py, &var.attributes)?,
                    storage,
                )?)?;
            } else {
                items.append(var_to_py_tuple(py, var)?)?;
            }
        }
        Ok(items)
    }

    fn require_var_meta(&self, full_path: &str) -> PyResult<(Vec<u64>, DapVarKind)> {
        let var = self.dataset.variable(full_path).ok_or_else(|| {
            DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
        })?;
        Ok((var.shape(), var.kind.clone()))
    }
}

#[pymethods]
impl DapDatasetHandle {
    #[staticmethod]
    #[pyo3(signature = (
        url,
        *,
        version=None,
        timeout_s=30.0,
        connect_timeout_s=10.0,
        read_timeout_s=30.0,
        max_retries=3,
        retry_base_backoff_s=0.1,
        retry_max_backoff_s=5.0,
        headers=None,
        follow_redirects=true,
        max_redirects=None,
        fetch_dap2_das=true,
        dap4_checksum="verify",
        send_dap4_checksum_param=false,
        max_response_bytes=None,
        max_read_bytes=None,
        max_elements=None,
        security=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "exposes DapClientOptions, HttpClientConfig, and DapLimits knobs directly"
    )]
    fn open(
        py: Python<'_>,
        url: &str,
        version: Option<&str>,
        timeout_s: f64,
        connect_timeout_s: f64,
        read_timeout_s: f64,
        max_retries: usize,
        retry_base_backoff_s: f64,
        retry_max_backoff_s: f64,
        headers: Option<Vec<(String, String)>>,
        follow_redirects: bool,
        max_redirects: Option<usize>,
        fetch_dap2_das: bool,
        dap4_checksum: &str,
        send_dap4_checksum_param: bool,
        max_response_bytes: Option<u64>,
        max_read_bytes: Option<u64>,
        max_elements: Option<u64>,
        security: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let parsed_ver = parse_dap_version(version)?;
        let parsed_security = crate::security::parse_security_arg(security)?;
        let timeout = validate_duration("timeout_s", timeout_s, false)?;
        let connect_timeout = validate_duration("connect_timeout_s", connect_timeout_s, false)?;
        let read_timeout = validate_duration("read_timeout_s", read_timeout_s, false)?;
        let base_backoff = validate_duration("retry_base_backoff_s", retry_base_backoff_s, true)?;
        let max_backoff = validate_duration("retry_max_backoff_s", retry_max_backoff_s, true)?;
        if max_backoff < base_backoff {
            return Err(PyValueError::new_err(
                "retry_max_backoff_s must be >= retry_base_backoff_s",
            ));
        }
        let checksum_mode = parse_checksum_mode(dap4_checksum)?;
        let (eff_resp, eff_read, eff_chunk) =
            crate::security::merge_dap_limits(parsed_security, max_response_bytes, max_read_bytes);
        let mut limits = DapLimits::default();
        if let Some(v) = eff_resp {
            limits.max_response_bytes = limits.max_response_bytes.min(v);
        }
        if let Some(v) = eff_read {
            limits.max_read_bytes = limits.max_read_bytes.min(v);
        }
        if let Some(v) = eff_chunk {
            limits.max_chunk_bytes = limits.max_chunk_bytes.min(v);
        }
        if let Some(v) = max_elements {
            limits.max_elements = v;
        }
        if let Some(v) = max_redirects {
            limits.max_redirects = v;
        }
        let mut http_cfg = HttpClientConfig::default();
        http_cfg.connect_timeout = connect_timeout;
        http_cfg.read_timeout = read_timeout;
        http_cfg.follow_redirects = follow_redirects;
        http_cfg.retry = RetryPolicy {
            max_retries,
            base_backoff,
            max_backoff,
        };
        if let Some(hdrs) = headers {
            http_cfg.extra_headers = hdrs;
        }
        let opts = DapClientOptions {
            version: parsed_ver,
            timeout,
            limits,
            dap4_checksum: checksum_mode,
            send_dap4_checksum_param,
            fetch_dap2_das,
        };
        let url_owned = url.to_string();
        let (dataset, root_group) = detach_serial(py, move || {
            let ds = DapDataset::open(&url_owned, StdHttpTransport::new(http_cfg), opts)?;
            let mut root = ds.to_nc_group()?;
            normalize_dap_dim_names(&mut root);
            Ok::<_, netcdf_dap::Error>((ds, root))
        })
        .map_err(dap_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(dataset),
            root_group,
        })
    }

    #[getter]
    fn protocol(&self) -> &'static str {
        match self.dataset.protocol() {
            DapVersion::Dap2 => "dap2",
            DapVersion::Dap4 => "dap4",
        }
    }

    #[getter]
    fn base_url(&self) -> String {
        self.dataset.base_url()
    }

    #[getter]
    fn format(&self) -> &'static str {
        match self.dataset.protocol() {
            DapVersion::Dap2 => "DAP2",
            DapVersion::Dap4 => "DAP4",
        }
    }

    #[getter]
    fn storage_mode(&self) -> &'static str {
        self.protocol()
    }

    #[getter]
    fn resolved_storage_mode(&self) -> &'static str {
        self.protocol()
    }

    #[getter]
    fn filesystem_kind(&self) -> &'static str {
        "remote"
    }

    #[getter]
    fn storage_medium(&self) -> &'static str {
        "unknown"
    }

    #[getter]
    fn file_locking(&self) -> &'static str {
        "none"
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn group_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyTuple>> {
        group_metadata_py(
            py,
            &self.root_group,
            group_path,
            schema_version,
            &Self::build_var_list,
        )
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn walk_groups_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyList>> {
        walk_groups_metadata_py(
            py,
            &self.root_group,
            group_path,
            schema_version,
            &Self::build_var_list,
        )
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_filters<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let _ = self.require_var_meta(&full_path)?;
        Ok(PyList::empty(py).unbind())
    }

    #[pyo3(signature = (name, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let _ = decode_complex;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
        let ds_cloned = Arc::clone(&self.dataset);
        let arr = detach_serial(py, move || ds_cloned.read_variable(&full_path))
            .map_err(dap_err_to_py)?;
        let ops: Vec<PostAxisOp> = Vec::new();
        dap_array_to_py(py, arr, &kind, &ops, &out_shape)
    }

    #[pyo3(signature = (name, selections, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let _ = decode_complex;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        let (slice_info, out_shape) = parse_selections(selections, &shape, &full_path)?;
        if out_shape.contains(&0) {
            return dap_var_empty_array(py, &kind, &out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let arr = detach_serial(py, move || {
            ds_cloned.read_variable_slice(&full_path, &slice_info)
        })
        .map_err(dap_err_to_py)?;
        let ops: Vec<PostAxisOp> = Vec::new();
        dap_array_to_py(py, arr, &kind, &ops, &out_shape)
    }

    #[pyo3(signature = (name, axes, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_outer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        crate::validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        if shape.is_empty() {
            if !axes.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "selection rank {} does not match variable '{}' rank 0",
                    axes.len(),
                    full_path
                )));
            }
            return self.read_variable(
                py,
                name,
                group_path,
                decode_complex,
                compound_mode,
                enum_mode,
            );
        }
        let plan = parse_outer_axes_to_plan(axes, &shape, &full_path)?;
        if plan.is_empty {
            return dap_var_empty_array(py, &kind, &plan.out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let slice_info = plan.server_slice;
        let arr = detach_serial(py, move || {
            ds_cloned.read_variable_slice(&full_path, &slice_info)
        })
        .map_err(dap_err_to_py)?;
        dap_array_to_py(py, arr, &kind, &plan.post_ops, &plan.out_shape)
    }

    #[pyo3(signature = (requests))]
    fn read_variables<'py>(
        &self,
        py: Python<'py>,
        requests: Vec<(String, Option<Vec<(bool, u64, u64, u64)>>)>,
    ) -> PyResult<Py<PyList>> {
        let mut owned_reqs: Vec<(String, Option<NcSliceInfo>, Vec<usize>, DapVarKind)> =
            Vec::with_capacity(requests.len());
        for (path, opt_sels) in requests {
            let (shape, kind) = self.require_var_meta(&path)?;
            let (slice_opt, out_shape) = match opt_sels {
                Some(sels) => {
                    let (si, os) = parse_selections(sels, &shape, &path)?;
                    (Some(si), os)
                }
                None => {
                    let os = shape
                        .iter()
                        .map(|&d| usize::try_from(d))
                        .collect::<Result<_, _>>()
                        .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
                    (None, os)
                }
            };
            owned_reqs.push((path, slice_opt, out_shape, kind));
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let fetched_meta: Vec<(String, Option<NcSliceInfo>)> = owned_reqs
            .iter()
            .map(|(p, s, _, _)| (p.clone(), s.clone()))
            .collect();
        let results = detach_serial(py, move || {
            let refs: Vec<(&str, Option<&NcSliceInfo>)> = fetched_meta
                .iter()
                .map(|(p, s)| (p.as_str(), s.as_ref()))
                .collect();
            ds_cloned.read_variables(&refs)
        })
        .map_err(dap_err_to_py)?;
        let out = PyList::empty(py);
        for (arr, (_, _, out_shape, kind)) in results.into_iter().zip(owned_reqs.into_iter()) {
            let ops: Vec<PostAxisOp> = Vec::new();
            out.append(dap_array_to_py(py, arr, &kind, &ops, &out_shape)?)?;
        }
        Ok(out.unbind())
    }
}

/// Fast metadata-only probe checking whether a local directory or `.zip` holds Zarr/NCZarr root metadata.
#[pyfunction]
fn is_nczarr_store(py: Python<'_>, path: &str) -> bool {
    let path_owned = path.to_string();
    detach_serial(py, move || {
        let p = std::path::Path::new(&path_owned);
        if p.is_dir() {
            return [".zmetadata", ".zgroup", ".zarray", "zarr.json"]
                .iter()
                .any(|marker| p.join(marker).is_file());
        }
        if p.is_file() && path_owned.to_ascii_lowercase().ends_with(".zip") {
            let Ok(store) = ZipStore::open(&path_owned) else {
                return false;
            };
            return [".zmetadata", ".zgroup", ".zarray", "zarr.json"]
                .iter()
                .any(|marker| store.exists(marker).unwrap_or(false));
        }
        false
    })
}

static ZIP_TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct TempFileGuard {
    path: std::path::PathBuf,
    active: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn write_zip_atomic(
    zip_path: &str,
    comp: ZipCompression,
    mem: &MemoryStore,
) -> netcdf_nczarr::Result<()> {
    let target = std::path::Path::new(zip_path);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("archive.zip");
    let seq = ZIP_TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    let mut guard = TempFileGuard {
        path: tmp_path.clone(),
        active: true,
    };
    let mut zw = ZipStoreWriter::new(file, comp);
    for key in mem.list_prefix("")? {
        if let Some(bytes) = mem.get(&key)? {
            zw.put(&key, &bytes)?;
        }
    }
    zw.finish()?;
    std::fs::rename(&tmp_path, target)?;
    guard.active = false;
    Ok(())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NczarrDatasetHandle>()?;
    m.add_class::<NczarrWriterHandle>()?;
    m.add_class::<DapDatasetHandle>()?;
    m.add_function(wrap_pyfunction!(is_nczarr_store, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zarr_dtype_numpy_descr_is_little_endian() {
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::Int16), "<i2");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::UInt16), "<u2");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::Int32), "<i4");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::UInt32), "<u4");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::Int64), "<i8");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::UInt64), "<u8");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::Float32), "<f4");
        assert_eq!(zarr_dtype_numpy_descr(&ZarrDType::Float64), "<f8");
        assert_eq!(nc_tag_numpy_descr("S1", false), Some("|S1"));
        assert_eq!(nc_tag_numpy_descr("f4", false), Some("=f4"));
    }

    #[test]
    fn apply_post_ops_bytes_rejects_short_buffer() {
        let short = vec![1u8, 2, 3, 4];
        assert!(apply_post_ops_bytes(
            short.clone(),
            &[2, 2],
            2,
            &[PostAxisOp::Flip, PostAxisOp::Identity],
            &[2, 2]
        )
        .is_err());
        assert!(apply_post_ops_bytes(
            short,
            &[2, 2],
            2,
            &[PostAxisOp::Identity, PostAxisOp::Identity],
            &[2, 2]
        )
        .is_err());
        assert!(apply_post_ops_vec(
            vec![1i32, 2],
            &[2, 2],
            &[PostAxisOp::Flip, PostAxisOp::Identity],
            &[2, 2]
        )
        .is_err());
    }

    #[test]
    fn format_http_key_url_preserves_query_and_strips_fragment() {
        assert_eq!(
            format_http_key_url(
                "http://127.0.0.1:8000/zarr/?token=abc#mode=nczarr,bytes",
                "temp/c/0"
            ),
            "http://127.0.0.1:8000/zarr/temp/c/0?token=abc"
        );
        assert_eq!(
            format_http_key_url("http://127.0.0.1:8000/zarr", "/zarr.json"),
            "http://127.0.0.1:8000/zarr/zarr.json"
        );
    }

    #[test]
    fn validate_http_206_range_checks_bounds_and_headers() {
        let req = ByteRange::Range {
            start: 4,
            end: Some(8),
        };
        assert!(validate_http_206_range("k", req, Some("bytes 4-7/10"), 4).is_ok());
        assert!(validate_http_206_range("k", req, Some("bytes 0-3/10"), 4).is_err());
        assert!(validate_http_206_range("k", req, None, 4).is_err());
        assert!(validate_http_206_range("k", req, Some("bytes */10"), 4).is_err());
        assert!(validate_http_206_range("k", req, Some("bytes 4-7/10"), 3).is_err());
        assert!(validate_http_206_range(
            "k",
            ByteRange::Range {
                start: 4,
                end: Some(20)
            },
            Some("bytes 4-9/10"),
            6
        )
        .is_ok());
        assert!(
            validate_http_206_range("k", ByteRange::Suffix(4), Some("bytes 6-9/10"), 4).is_ok()
        );
        assert!(
            validate_http_206_range("k", ByteRange::Suffix(4), Some("bytes 0-3/10"), 4).is_err()
        );
        assert_eq!(parse_head_content_length("k", Some("42")).ok(), Some(42));
        assert!(parse_head_content_length("k", None).is_err());
        assert!(parse_head_content_length("k", Some("abc")).is_err());
    }

    #[test]
    fn http_zarr_and_nczarr_limits_clamp_without_raising_defaults() {
        let base = DapLimits::default();
        let (chunk_lim, meta_lim) =
            build_http_zarr_limits(Some(512 * 1024 * 1024), Some(512 * 1024 * 1024));
        assert_eq!(chunk_lim.max_response_bytes, base.max_response_bytes);
        assert_eq!(chunk_lim.max_read_bytes, base.max_read_bytes);
        assert_eq!(chunk_lim.max_chunk_bytes, base.max_chunk_bytes);
        assert_eq!(meta_lim.max_response_bytes, base.max_response_bytes);
        assert_eq!(meta_lim.max_read_bytes, base.max_read_bytes);

        let (tight_chunk, tight_meta) = build_http_zarr_limits(Some(64), Some(128));
        assert_eq!(tight_chunk.max_response_bytes, 64);
        assert_eq!(tight_chunk.max_read_bytes, 64);
        assert_eq!(tight_chunk.max_chunk_bytes, 64);
        assert_eq!(tight_meta.max_response_bytes, 128);
        assert_eq!(tight_meta.max_read_bytes, 128);

        let mut sec = crate::security::PySecurityLimits::base_default();
        sec.inner.max_total_alloc_bytes = 8;
        assert_eq!(
            crate::security::merge_nczarr_limits(Some(sec), None, None, None),
            (Some(8), Some(8), Some(8))
        );
        assert_eq!(
            crate::security::merge_dap_limits(Some(sec), None, None),
            (Some(8), Some(8), Some(8))
        );
        assert!(is_nczarr_limit_msg(
            "chunk (32 bytes) exceeds max_chunk_bytes (8)"
        ));
        assert!(is_nczarr_limit_msg(
            "meta (17 bytes) exceeds max_metadata_bytes (8)"
        ));
        assert!(is_nczarr_limit_msg(
            "ZIP entry 'a' (32 bytes) exceeds max_zip_entry_bytes (8)"
        ));
        assert!(is_nczarr_limit_msg(
            "ZIP entry count 9 exceeds max_zip_entries (8)"
        ));
        assert!(is_nczarr_limit_msg(
            "decompressed Blosc chunk (64 bytes) exceeds limit (8)"
        ));
        assert!(is_nczarr_limit_msg(
            "Zstd frame window size exceeds safety limit"
        ));
    }
}
