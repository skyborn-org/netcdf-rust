//! Thin PyO3 bindings exposing pure-Rust `netcdf-nczarr` and `netcdf-dap` to Python.
//!
//! Zero protocol logic is duplicated here: all metadata parsing, codecs, sharding,
//! constraint-expression builders, wire decoding, and direct HTTP/1.1 I/O delegate
//! straight to `netcdf_reader::netcdf_nczarr` and `netcdf_reader::netcdf_dap` with
//! the GIL released via `py.detach`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use netcdf_core::{NcAttrValue, NcAttribute, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType};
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
    io_err_to_py, ChecksumError, DatasetNotFoundError, GroupNotFoundError, NetcdfError,
    ResourceLimitError, SliceOutOfBoundsError, UnsupportedEncodingError,
};
use crate::{
    array_to_object_py, attrs_to_py_dict, bytes_to_numpy_array, dims_to_py_list,
    empty_object_array_py, nc_type_str, parse_selections, qualify_var_path, validate_num_threads,
    var_to_py_tuple,
};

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
        netcdf_dap::Error::LimitExceeded { .. } => ResourceLimitError::new_err(msg),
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
    let dt = match trimmed.to_ascii_lowercase().as_str() {
        "b1" | "bool" => ZarrDType::Bool,
        "i1" | "int8" => ZarrDType::Int8,
        "u1" | "uint8" => ZarrDType::UInt8,
        "i2" | "int16" => ZarrDType::Int16,
        "u2" | "uint16" => ZarrDType::UInt16,
        "i4" | "int32" => ZarrDType::Int32,
        "u4" | "uint32" => ZarrDType::UInt32,
        "i8" | "int64" => ZarrDType::Int64,
        "u8" | "uint64" => ZarrDType::UInt64,
        "f4" | "float32" => ZarrDType::Float32,
        "f8" | "float64" => ZarrDType::Float64,
        "string" | "str" | "o" | "object" => ZarrDType::VLenString,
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
        ZarrDType::Bool => "b1".to_string(),
        ZarrDType::Int8 => "i1".to_string(),
        ZarrDType::UInt8 => "u1".to_string(),
        ZarrDType::Int16 => "=i2".to_string(),
        ZarrDType::UInt16 => "=u2".to_string(),
        ZarrDType::Int32 => "=i4".to_string(),
        ZarrDType::UInt32 => "=u4".to_string(),
        ZarrDType::Int64 => "=i8".to_string(),
        ZarrDType::UInt64 => "=u8".to_string(),
        ZarrDType::Float32 => "=f4".to_string(),
        ZarrDType::Float64 => "=f8".to_string(),
        ZarrDType::FixedBytes(n) => format!("|S{n}"),
        ZarrDType::FixedString(n) => format!("<U{n}"),
        ZarrDType::VLenString => "object".to_string(),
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

fn walk_groups<'py, F>(
    py: Python<'py>,
    group: &NcGroup,
    current_path: &str,
    build_vars: &F,
    out: &mut Vec<Bound<'py, PyTuple>>,
) -> PyResult<()>
where
    F: Fn(Python<'py>, &NcGroup, &str) -> PyResult<Bound<'py, PyList>>,
{
    let dims = dims_to_py_list(py, &group.dimensions)?;
    let vars = build_vars(py, group, current_path)?;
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
        walk_groups(py, child, &child_path, build_vars, out)?;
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

struct OuterSlicePlan {
    is_empty: bool,
    server_slice: NcSliceInfo,
    wire_shape: Vec<usize>,
    post_ops: Vec<PostAxisOp>,
    out_shape: Vec<usize>,
}

fn normalize_index_i64(idx: i64, dim_len: u64, axis: usize) -> PyResult<u64> {
    let dim_i64 = i64::try_from(dim_len)
        .map_err(|_| SliceOutOfBoundsError::new_err("dimension length exceeds i64"))?;
    let mut adj = idx;
    if adj < 0 {
        adj = adj
            .checked_add(dim_i64)
            .ok_or_else(|| SliceOutOfBoundsError::new_err("index overflow"))?;
    }
    if adj < 0 || adj >= dim_i64 {
        return Err(SliceOutOfBoundsError::new_err(format!(
            "index {idx} is out of bounds for axis {axis} with size {dim_len}"
        )));
    }
    u64::try_from(adj).map_err(|_| SliceOutOfBoundsError::new_err("negative index"))
}

fn python_slice_bounds(
    dim_len: u64,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> PyResult<(u64, u64, u64, bool, u64)> {
    if step == 0 {
        return Err(PyValueError::new_err("slice step cannot be zero"));
    }
    let dim_i64 = i64::try_from(dim_len)
        .map_err(|_| SliceOutOfBoundsError::new_err("dimension length exceeds i64"))?;
    if step > 0 {
        let mut s = start.unwrap_or(0);
        if s < 0 {
            s = s.saturating_add(dim_i64).max(0);
        } else if s > dim_i64 {
            s = dim_i64;
        }
        let mut e = stop.unwrap_or(dim_i64);
        if e < 0 {
            e = e.saturating_add(dim_i64).max(0);
        } else if e > dim_i64 {
            e = dim_i64;
        }
        let s_u = u64::try_from(s).map_err(|_| PyValueError::new_err("invalid slice start"))?;
        let e_u = u64::try_from(e).map_err(|_| PyValueError::new_err("invalid slice stop"))?;
        let st_u = u64::try_from(step).map_err(|_| PyValueError::new_err("invalid slice step"))?;
        let count = if e_u <= s_u {
            0
        } else {
            (e_u - s_u - 1) / st_u + 1
        };
        Ok((s_u, e_u, st_u, false, count))
    } else {
        let abs_step = step
            .checked_neg()
            .ok_or_else(|| PyValueError::new_err("slice step overflow"))?;
        let st_u =
            u64::try_from(abs_step).map_err(|_| PyValueError::new_err("invalid slice step"))?;
        let last_valid = dim_i64 - 1;
        let s = match start {
            None => last_valid,
            Some(raw) if raw < 0 => raw.saturating_add(dim_i64).max(-1),
            Some(raw) => raw.min(last_valid),
        };
        let e = match stop {
            None => -1,
            Some(raw) if raw < 0 => raw.saturating_add(dim_i64).max(-1),
            Some(raw) => raw.min(last_valid),
        };
        if s <= e {
            return Ok((0, 0, st_u, true, 0));
        }
        let diff = u64::try_from(s - e - 1).map_err(|_| PyValueError::new_err("slice overflow"))?;
        let count = diff / st_u + 1;
        let min_idx = u64::try_from(s).map_err(|_| PyValueError::new_err("invalid slice"))?
            - (count - 1) * st_u;
        let max_idx_excl = u64::try_from(s)
            .map_err(|_| PyValueError::new_err("invalid slice"))?
            .saturating_add(1);
        Ok((min_idx, max_idx_excl, st_u, true, count))
    }
}

fn parse_outer_axes_to_plan(
    axes: Vec<Bound<'_, PyAny>>,
    shape: &[u64],
    var_name: &str,
) -> PyResult<OuterSlicePlan> {
    if axes.len() != shape.len() {
        return Err(PyValueError::new_err(format!(
            "axis selection rank {} does not match variable '{}' rank {}",
            axes.len(),
            var_name,
            shape.len()
        )));
    }
    let mut selections = Vec::with_capacity(axes.len());
    let mut wire_shape = Vec::with_capacity(axes.len());
    let mut post_ops = Vec::with_capacity(axes.len());
    let mut out_shape = Vec::with_capacity(axes.len());
    let mut is_empty = false;

    for (axis, (spec, &dim_len)) in axes.into_iter().zip(shape.iter()).enumerate() {
        let tup = spec.cast::<PyTuple>()?;
        let kind: String = tup.get_item(0)?.extract()?;
        match kind.as_str() {
            "i" => {
                let raw: i64 = tup.get_item(1)?.extract()?;
                let idx = normalize_index_i64(raw, dim_len, axis)?;
                selections.push(NcSliceInfoElem::Index(idx));
            }
            "s" => {
                let start: Option<i64> = tup.get_item(1)?.extract()?;
                let stop: Option<i64> = tup.get_item(2)?.extract()?;
                let step: i64 = tup.get_item(3)?.extract()?;
                let (s, e, st, flip, count) = python_slice_bounds(dim_len, start, stop, step)?;
                let count_usize = usize::try_from(count)
                    .map_err(|_| PyValueError::new_err("slice extent exceeds usize"))?;
                if count == 0 {
                    is_empty = true;
                }
                selections.push(NcSliceInfoElem::Slice {
                    start: s,
                    end: e,
                    step: st,
                });
                wire_shape.push(count_usize);
                out_shape.push(count_usize);
                post_ops.push(if flip {
                    PostAxisOp::Flip
                } else {
                    PostAxisOp::Identity
                });
            }
            "a" => {
                let raw_arr = tup.get_item(1)?;
                let raw_indices: Vec<i64> = if let Ok(v) = raw_arr.extract::<Vec<i64>>() {
                    v
                } else {
                    raw_arr.call_method0("tolist")?.extract::<Vec<i64>>()?
                };
                if raw_indices.is_empty() {
                    is_empty = true;
                    selections.push(NcSliceInfoElem::Slice {
                        start: 0,
                        end: 0,
                        step: 1,
                    });
                    wire_shape.push(0);
                    out_shape.push(0);
                    post_ops.push(PostAxisOp::Identity);
                    continue;
                }
                let mut norm = Vec::with_capacity(raw_indices.len());
                let mut min_i = u64::MAX;
                let mut max_i = 0u64;
                for r in raw_indices {
                    let idx = normalize_index_i64(r, dim_len, axis)?;
                    min_i = min_i.min(idx);
                    max_i = max_i.max(idx);
                    norm.push(idx);
                }
                let span_len = max_i.saturating_sub(min_i).saturating_add(1);
                let span_usize = usize::try_from(span_len)
                    .map_err(|_| PyValueError::new_err("gather span exceeds usize"))?;
                let rel: Vec<usize> = norm
                    .into_iter()
                    .map(|idx| usize::try_from(idx - min_i))
                    .collect::<Result<_, _>>()
                    .map_err(|_| PyValueError::new_err("gather offset exceeds usize"))?;
                let out_len = rel.len();
                let is_identity =
                    rel.len() == span_usize && rel.iter().enumerate().all(|(i, &r)| i == r);
                selections.push(NcSliceInfoElem::Slice {
                    start: min_i,
                    end: max_i.saturating_add(1),
                    step: 1,
                });
                wire_shape.push(span_usize);
                out_shape.push(out_len);
                post_ops.push(if is_identity {
                    PostAxisOp::Identity
                } else {
                    PostAxisOp::Gather(rel)
                });
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported outer axis spec '{other}'"
                )));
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

fn row_major_strides(shape: &[usize]) -> PyResult<Vec<usize>> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1]
            .checked_mul(shape[i + 1])
            .ok_or_else(|| PyValueError::new_err("array stride overflow"))?;
    }
    Ok(strides)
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

fn apply_post_ops_bytes(
    src: Vec<u8>,
    wire_shape: &[usize],
    elem_size: usize,
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Vec<u8>> {
    if !post_ops_need_transform(ops) {
        return Ok(src);
    }
    let out_elems = out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("output element count overflow"))?;
    let total_bytes = out_elems
        .checked_mul(elem_size)
        .ok_or_else(|| PyValueError::new_err("output byte size overflow"))?;
    let mut out = vec![0u8; total_bytes];
    if out_elems == 0 {
        return Ok(out);
    }
    let ndim = out_shape.len();
    let src_strides = row_major_strides(wire_shape)?;
    let mut coords = vec![0usize; ndim];
    for dst_flat in 0..out_elems {
        let mut src_flat = 0usize;
        for d in 0..ndim {
            let s_idx = map_post_coord(&ops[d], coords[d], wire_shape[d]);
            src_flat += s_idx * src_strides[d];
        }
        let s_off = src_flat * elem_size;
        let d_off = dst_flat * elem_size;
        if let (Some(src_sl), Some(dst_sl)) = (
            src.get(s_off..s_off + elem_size),
            out.get_mut(d_off..d_off + elem_size),
        ) {
            dst_sl.copy_from_slice(src_sl);
        }
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(out)
}

fn apply_post_ops_vec<T: Clone>(
    src: Vec<T>,
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Vec<T>> {
    if !post_ops_need_transform(ops) {
        return Ok(src);
    }
    let out_elems = out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("output element count overflow"))?;
    let mut out = Vec::with_capacity(out_elems);
    if out_elems == 0 {
        return Ok(out);
    }
    let ndim = out_shape.len();
    let src_strides = row_major_strides(wire_shape)?;
    let mut coords = vec![0usize; ndim];
    for _ in 0..out_elems {
        let mut src_flat = 0usize;
        for d in 0..ndim {
            let s_idx = map_post_coord(&ops[d], coords[d], wire_shape[d]);
            src_flat += s_idx * src_strides[d];
        }
        if let Some(val) = src.get(src_flat) {
            out.push(val.clone());
        }
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(out)
}

/// Read-only HTTP/1.1 `ObjectStoreAdapter` delegating to `netcdf_dap::StdHttpTransport`
/// (strictly direct-only; zero proxy reading; supports byte-range Zarr v3 sharding).
struct HttpZarrAdapter {
    base_url: String,
    transport: StdHttpTransport,
    timeout: Duration,
    limits: DapLimits,
}

impl HttpZarrAdapter {
    fn key_url(&self, key: &str) -> String {
        format!("{}/{}", self.base_url.trim_end_matches('/'), key)
    }
}

impl ObjectStoreAdapter for HttpZarrAdapter {
    fn head(&self, key: &str) -> netcdf_nczarr::Result<Option<u64>> {
        let req = DapRequest::head(self.key_url(key), self.timeout);
        let resp = self
            .transport
            .execute(&req, &self.limits)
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
        let len = resp
            .header("content-length")
            .and_then(parse_content_length_value)
            .unwrap_or(0);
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
            .execute(&req, &self.limits)
            .map_err(|e| netcdf_nczarr::Error::Io(std::io::Error::other(e.to_string())))?;
        if resp.status == 404 {
            return Ok(None);
        }
        if resp.status == 206 {
            if let Some(cr) = resp.header("content-range") {
                if let Some((Some((start_b, end_incl)), _)) = parse_content_range_header(cr) {
                    let expected = end_incl.saturating_sub(start_b).saturating_add(1);
                    if u64::try_from(resp.body.len()).unwrap_or(u64::MAX) != expected {
                        return Err(netcdf_nczarr::Error::Io(std::io::Error::other(format!(
                            "short HTTP 206 body for '{key}': expected {expected} bytes, got {}",
                            resp.body.len()
                        ))));
                    }
                }
            }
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
            return Ok(Some(resp.body.get(su..eu).unwrap_or(&[]).to_vec()));
        }
        Ok(Some(resp.body))
    }

    fn put(&self, key: &str, _value: &[u8]) -> netcdf_nczarr::Result<()> {
        Err(netcdf_nczarr::Error::ReadOnlyStore(key.to_string()))
    }

    fn delete(&self, key: &str) -> netcdf_nczarr::Result<()> {
        Err(netcdf_nczarr::Error::ReadOnlyStore(key.to_string()))
    }

    fn list_prefix(&self, _prefix: &str) -> netcdf_nczarr::Result<Vec<String>> {
        Ok(Vec::new())
    }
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
}

impl NczarrDatasetHandle {
    fn build_var_list<'py>(
        &self,
        py: Python<'py>,
        group: &NcGroup,
        group_path: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for var in &group.variables {
            let full_path = qualify_var_path(group_path, &var.name);
            let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
            let shape: Vec<u64> = var.shape();
            let attrs = attrs_to_py_dict(py, &var.attributes)?;
            let mut dtype_tag = nc_type_str(&var.dtype).to_string();
            let mut chunk_shape: Option<Vec<u64>> = var.chunk_shape().map(|c| c.to_vec());
            if let Some(meta) = self.dataset.array_metadata(&full_path) {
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
        Ok(items)
    }

    fn finish_bytes<'py>(
        py: Python<'py>,
        raw: Vec<u8>,
        dtype: &ZarrDType,
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        let descr = zarr_dtype_numpy_descr(dtype);
        if descr == "object" {
            return Err(UnsupportedEncodingError::new_err(
                "variable-length string chunk decoding is not supported yet",
            ));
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
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let timeout = validate_duration("timeout_s", timeout_s, false)?;
        let limits = build_codec_limits(
            max_chunk_bytes,
            max_metadata_bytes,
            max_zip_entry_bytes,
            max_zip_entries,
        );
        let parsed = parse_nczarr_uri(uri).map_err(nczarr_err_to_py)?;
        let is_http_backend = parsed.store_kind == StoreKind::Http
            || (matches!(parsed.scheme.as_str(), "http" | "https")
                && parsed.store_kind == StoreKind::Bytes);
        let (storage_kind, fs_kind) = if is_http_backend {
            ("http", "remote")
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
        let ds = py
            .detach(move || {
                if is_http_backend {
                    let mut http_cfg = HttpClientConfig::default();
                    http_cfg.read_timeout = timeout;
                    http_cfg.connect_timeout = timeout.min(Duration::from_secs(10));
                    let adapter = HttpZarrAdapter {
                        base_url: target_owned,
                        transport: StdHttpTransport::new(http_cfg),
                        timeout,
                        limits: DapLimits::default(),
                    };
                    let store: Arc<dyn ZarrStore> = Arc::new(ObjectStore::new(adapter));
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
    ))]
    fn open_directory(
        py: Python<'_>,
        path: &str,
        try_consolidated: bool,
        max_chunk_bytes: Option<usize>,
        max_metadata_bytes: Option<usize>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let limits = build_codec_limits(max_chunk_bytes, max_metadata_bytes, None, None);
        let path_owned = path.to_string();
        let opts = OpenOptions {
            try_consolidated,
            limits,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let ds = py
            .detach(move || {
                let store = DirectoryStore::open(&path_owned)?;
                NczarrDataset::open(Arc::new(store), opts)
            })
            .map_err(nczarr_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(ds),
            storage_kind: "directory",
            fs_kind: "local",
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
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let limits = build_codec_limits(
            max_chunk_bytes,
            max_metadata_bytes,
            max_zip_entry_bytes,
            max_zip_entries,
        );
        let path_owned = path.to_string();
        let opts = OpenOptions {
            try_consolidated,
            limits,
            registry: Default::default(),
            num_threads: checked_threads,
        };
        let ds = py
            .detach(move || {
                let store = ZipStore::open_with_limits(&path_owned, limits)?;
                NczarrDataset::open(Arc::new(store), opts)
            })
            .map_err(nczarr_err_to_py)?;
        Ok(Self {
            dataset: Arc::new(ds),
            storage_kind: "zip",
            fs_kind: "local",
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
        let _ = schema_version;
        let group = find_group(self.dataset.root_group(), group_path)?;
        let dims = dims_to_py_list(py, &group.dimensions)?;
        let vars = self.build_var_list(py, group, group_path.unwrap_or(""))?;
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

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn walk_groups_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyList>> {
        let _ = schema_version;
        let start = find_group(self.dataset.root_group(), group_path)?;
        let start_path = join_group_path("", group_path.unwrap_or(""));
        let mut out = Vec::new();
        walk_groups(
            py,
            start,
            &start_path,
            &|p, g, gp| self.build_var_list(p, g, gp),
            &mut out,
        )?;
        Ok(PyList::new(py, out)?.unbind())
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
        let raw = py
            .detach(move || ds_cloned.read_chunk_bytes(&path_owned, &chunk_coords))
            .map_err(nczarr_err_to_py)?;
        Self::finish_bytes(py, raw, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, group_path=None, decode_complex=true, compound_mode="dict"))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let _ = (decode_complex, compound_mode);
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
        let raw = py
            .detach(move || ds_cloned.read_variable_bytes(&full_path))
            .map_err(nczarr_err_to_py)?;
        Self::finish_bytes(py, raw, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, selections, group_path=None, decode_complex=true, compound_mode="dict"))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let _ = (decode_complex, compound_mode);
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self
            .dataset
            .array_metadata(&full_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
            })?
            .clone();
        if meta.is_scalar {
            return self.read_variable(py, name, group_path, true, "dict");
        }
        let (slice_info, out_shape) = parse_selections(selections, &meta.shape, &full_path)?;
        let ds_cloned = Arc::clone(&self.dataset);
        let raw = py
            .detach(move || ds_cloned.read_variable_slice_bytes(&full_path, &slice_info))
            .map_err(nczarr_err_to_py)?;
        Self::finish_bytes(py, raw, &meta.dtype, &out_shape)
    }

    #[pyo3(signature = (name, axes, group_path=None))]
    fn read_outer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let meta = self
            .dataset
            .array_metadata(&full_path)
            .ok_or_else(|| {
                DatasetNotFoundError::new_err(format!("variable '{full_path}' not found"))
            })?
            .clone();
        if meta.is_scalar {
            return self.read_variable(py, name, group_path, true, "dict");
        }
        let plan = parse_outer_axes_to_plan(axes, &meta.shape, &full_path)?;
        if plan.is_empty {
            return Self::finish_bytes(py, Vec::new(), &meta.dtype, &plan.out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let slice_info = plan.server_slice;
        let raw = py
            .detach(move || ds_cloned.read_variable_slice_bytes(&full_path, &slice_info))
            .map_err(nczarr_err_to_py)?;
        let elem_size = meta.dtype.byte_size();
        let transformed = apply_post_ops_bytes(
            raw,
            &plan.wire_shape,
            elem_size,
            &plan.post_ops,
            &plan.out_shape,
        )?;
        Self::finish_bytes(py, transformed, &meta.dtype, &plan.out_shape)
    }
}

/// Stateful writer handle wrapping `netcdf_nczarr::NczarrWriter` (directory or `.zip`).
#[pyclass(module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct NczarrWriterHandle {
    writer: Mutex<Option<NczarrWriter>>,
    zip_target: Option<(String, ZipCompression, Arc<MemoryStore>)>,
}

impl NczarrWriterHandle {
    fn with_writer<R>(
        &self,
        f: impl FnOnce(&mut NczarrWriter) -> netcdf_nczarr::Result<R>,
    ) -> PyResult<R> {
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
        let writer = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("NczarrWriterHandle is already finished"))?;
        f(writer).map_err(nczarr_err_to_py)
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
    ))]
    fn create(
        py: Python<'_>,
        path: &str,
        format: &str,
        consolidate: bool,
        separator: char,
        zip_compression: &str,
    ) -> PyResult<Self> {
        let zfmt = parse_zarr_format(format)?;
        if separator != '.' && separator != '/' {
            return Err(PyValueError::new_err("separator must be '.' or '/'"));
        }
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
                ZipCompression::Deflate(lvl.min(9))
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported zip_compression '{other}'; expected 'store' or 'deflate[:level]'"
                )));
            }
        };
        let target = parsed.target;
        let kind = parsed.store_kind;
        let opts = WriteOptions {
            consolidate,
            separator,
            registry: Default::default(),
        };
        let (writer, zip_target) = py
            .detach(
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
                        other => Err(netcdf_nczarr::Error::InvalidUri(format!(
                            "unsupported writer target store kind {other:?}"
                        ))),
                    }
                },
            )
            .map_err(nczarr_err_to_py)?;
        Ok(Self {
            writer: Mutex::new(Some(writer)),
            zip_target,
        })
    }

    fn create_group(&self, path: &str) -> PyResult<()> {
        self.with_writer(|w| w.create_group(path))
    }

    #[pyo3(signature = (group_path, name, size, is_unlimited=false))]
    fn define_dimension(
        &self,
        group_path: &str,
        name: &str,
        size: u64,
        is_unlimited: bool,
    ) -> PyResult<()> {
        self.with_writer(|w| w.define_dimension(group_path, name, size, is_unlimited))
    }

    fn resize_dimension(&self, group_path: &str, dim_name: &str, new_size: u64) -> PyResult<()> {
        self.with_writer(|w| w.resize_dimension(group_path, dim_name, new_size))
    }

    fn set_group_attribute(
        &self,
        group_path: &str,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = NcAttribute {
            name: name.to_string(),
            value: py_to_nc_attr_value(value)?,
        };
        self.with_writer(|w| w.set_group_attribute(group_path, attr))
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
                codecs: parsed_codecs.drain(..).collect(),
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
        self.with_writer(|w| w.define_variable(group_path, spec))
    }

    fn write_variable(&self, py: Python<'_>, var_path: &str, data: Vec<u8>) -> PyResult<()> {
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
        let mut writer = guard
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("NczarrWriterHandle is already finished"))?;
        let path_owned = var_path.to_string();
        let (res, writer) = py.detach(move || {
            let r = writer.write_variable_bytes(&path_owned, &data);
            (r, writer)
        });
        *guard = Some(writer);
        res.map_err(nczarr_err_to_py)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        let writer = {
            let mut guard = self
                .writer
                .lock()
                .map_err(|_| PyRuntimeError::new_err("NczarrWriterHandle lock poisoned"))?;
            guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("NczarrWriterHandle is already finished"))?
        };
        let zip_opt = self.zip_target.clone();
        py.detach(move || -> netcdf_nczarr::Result<()> {
            writer.finish()?;
            if let Some((zip_path, comp, mem)) = zip_opt {
                let mut zw = ZipStoreWriter::create(&zip_path, comp)?;
                for key in mem.list_prefix("")? {
                    if let Some(bytes) = mem.get(&key)? {
                        zw.put(&key, &bytes)?;
                    }
                }
                zw.finish()?;
            }
            Ok(())
        })
        .map_err(nczarr_err_to_py)
    }
}

fn dap_data_to_py<'py>(
    py: Python<'py>,
    data: DapData,
    kind: &DapVarKind,
    wire_shape: &[usize],
    ops: &[PostAxisOp],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    macro_rules! dap_num_to_py {
        ($vec:expr, $width:expr, $descr:expr) => {{
            let raw: Vec<u8> = $vec.into_iter().flat_map(|x| x.to_ne_bytes()).collect();
            let raw = apply_post_ops_bytes(raw, wire_shape, $width, ops, out_shape)?;
            bytes_to_numpy_array(
                py,
                &raw,
                $descr.into_pyobject(py)?.into_any().unbind(),
                out_shape,
            )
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
        DapData::Int8(v) => dap_num_to_py!(v, 1, "i1"),
        DapData::UInt8(v) => {
            let raw = apply_post_ops_bytes(v, wire_shape, 1, ops, out_shape)?;
            bytes_to_numpy_array(
                py,
                &raw,
                "u1".into_pyobject(py)?.into_any().unbind(),
                out_shape,
            )
        }
        DapData::Int16(v) => dap_num_to_py!(v, 2, "=i2"),
        DapData::UInt16(v) => dap_num_to_py!(v, 2, "=u2"),
        DapData::Int32(v) => dap_num_to_py!(v, 4, "=i4"),
        DapData::UInt32(v) => dap_num_to_py!(v, 4, "=u4"),
        DapData::Int64(v) => dap_num_to_py!(v, 8, "=i8"),
        DapData::UInt64(v) => dap_num_to_py!(v, 8, "=u8"),
        DapData::Float32(v) => dap_num_to_py!(v, 4, "=f4"),
        DapData::Float64(v) => dap_num_to_py!(v, 8, "=f8"),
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
    let tag = nc_type_str(&nc_type);
    let descr = match tag {
        "i1" | "u1" => tag,
        "S1" => "u1",
        "i2" => "=i2",
        "u2" => "=u2",
        "i4" => "=i4",
        "u4" => "=u4",
        "i8" => "=i8",
        "u8" => "=u8",
        "f4" => "=f4",
        "f8" => "=f8",
        _ => return empty_object_array_py(py, out_shape),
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
    ) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for var in &group.variables {
            items.append(var_to_py_tuple(py, var)?)?;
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
    ) -> PyResult<Self> {
        let parsed_ver = parse_dap_version(version)?;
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
        let mut limits = DapLimits::default();
        if let Some(v) = max_response_bytes {
            limits.max_response_bytes = v;
        }
        if let Some(v) = max_read_bytes {
            limits.max_read_bytes = v;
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
        let (dataset, root_group) = py
            .detach(move || {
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
        let _ = schema_version;
        let group = find_group(&self.root_group, group_path)?;
        let dims = dims_to_py_list(py, &group.dimensions)?;
        let vars = Self::build_var_list(py, group, group_path.unwrap_or(""))?;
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

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn walk_groups_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyList>> {
        let _ = schema_version;
        let start = find_group(&self.root_group, group_path)?;
        let start_path = join_group_path("", group_path.unwrap_or(""));
        let mut out = Vec::new();
        walk_groups(
            py,
            start,
            &start_path,
            &|p, g, gp| Self::build_var_list(p, g, gp),
            &mut out,
        )?;
        Ok(PyList::new(py, out)?.unbind())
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

    #[pyo3(signature = (name, group_path=None, decode_complex=true, compound_mode="dict"))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let _ = (decode_complex, compound_mode);
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
        let ds_cloned = Arc::clone(&self.dataset);
        let arr = py
            .detach(move || ds_cloned.read_variable(&full_path))
            .map_err(dap_err_to_py)?;
        let ops: Vec<PostAxisOp> = Vec::new();
        dap_array_to_py(py, arr, &kind, &ops, &out_shape)
    }

    #[pyo3(signature = (name, selections, group_path=None, decode_complex=true, compound_mode="dict"))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let _ = (decode_complex, compound_mode);
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        let (slice_info, out_shape) = parse_selections(selections, &shape, &full_path)?;
        if out_shape.contains(&0) {
            return dap_var_empty_array(py, &kind, &out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let arr = py
            .detach(move || ds_cloned.read_variable_slice(&full_path, &slice_info))
            .map_err(dap_err_to_py)?;
        let ops: Vec<PostAxisOp> = Vec::new();
        dap_array_to_py(py, arr, &kind, &ops, &out_shape)
    }

    #[pyo3(signature = (name, axes, group_path=None))]
    fn read_outer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, kind) = self.require_var_meta(&full_path)?;
        let plan = parse_outer_axes_to_plan(axes, &shape, &full_path)?;
        if plan.is_empty {
            return dap_var_empty_array(py, &kind, &plan.out_shape);
        }
        let ds_cloned = Arc::clone(&self.dataset);
        let slice_info = plan.server_slice;
        let arr = py
            .detach(move || ds_cloned.read_variable_slice(&full_path, &slice_info))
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
        let results = py
            .detach(move || {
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
    py.detach(move || {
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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NczarrDatasetHandle>()?;
    m.add_class::<NczarrWriterHandle>()?;
    m.add_class::<DapDatasetHandle>()?;
    m.add_function(wrap_pyfunction!(is_nczarr_store, m)?)?;
    Ok(())
}
