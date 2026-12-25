//! Zarr v2, NCZarr v2 (`_nczarr_*` and `_NCZARR_*`), and consolidated `.zmetadata` codec.

use crate::codec::{CodecLimits, CodecRegistry, CodecSpec};
use crate::dtype::{json_to_nc_attr, nc_attr_to_json, Endian, ZarrDType};
use crate::error::{Error, Result};
use crate::key::join_key;
use crate::metadata::{
    child_path, parse_bounded_json, ArrayMetadata, ArrayOrder, ChunkKeyEncoding, GroupMetadata,
    ZarrFormat,
};
use crate::store::ZarrStore;
use netcdf_core::{NcAttribute, NcDimension};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const ZGROUP_KEY: &str = ".zgroup";
pub const ZARRAY_KEY: &str = ".zarray";
pub const ZATTRS_KEY: &str = ".zattrs";
pub const ZMETADATA_KEY: &str = ".zmetadata";
pub const NCZARR_VERSION: &str = "2.0.0";
pub const NC_PROPERTIES_VALUE: &str = "version=2,netcdf=4.10.0,nczarr=2.0.0";

/// Result of parsing a complete Zarr v2 / NCZarr v2 store hierarchy.
#[derive(Debug, Clone)]
pub struct V2Hierarchy {
    pub groups: BTreeMap<String, GroupMetadata>,
    pub arrays: BTreeMap<String, ArrayMetadata>,
    pub format: ZarrFormat,
}

/// Parse a consolidated `.zmetadata` object in a single store fetch.
pub fn parse_consolidated_metadata(
    raw: &[u8],
    limits: &CodecLimits,
    registry: &CodecRegistry,
) -> Result<V2Hierarchy> {
    let doc = parse_bounded_json(raw, limits.max_metadata_bytes, ZMETADATA_KEY)?;
    let obj = doc
        .as_object()
        .ok_or_else(|| Error::InvalidMetadata(".zmetadata root must be a JSON object".into()))?;
    let version = obj
        .get("zarr_consolidated_format")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            Error::InvalidMetadata(".zmetadata missing integer 'zarr_consolidated_format'".into())
        })?;
    if version != 1 {
        return Err(Error::InvalidMetadata(format!(
            "unsupported zarr_consolidated_format {version} (expected 1)"
        )));
    }
    let meta = obj
        .get("metadata")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::InvalidMetadata(".zmetadata missing object 'metadata'".into()))?;
    if !meta.contains_key(ZGROUP_KEY) {
        return Err(Error::InvalidMetadata(
            ".zmetadata missing root '.zgroup' entry".into(),
        ));
    }
    build_hierarchy_from_map(meta, registry)
}

/// Build a Zarr v2 / NCZarr v2 hierarchy directly by walking keys in `store`.
pub fn load_hierarchy_from_store(
    store: &dyn ZarrStore,
    limits: &CodecLimits,
    registry: &CodecRegistry,
) -> Result<V2Hierarchy> {
    let mut meta = Map::new();
    let mut queue = vec![String::new()];
    let mut visited = BTreeSet::new();

    while let Some(prefix) = queue.pop() {
        if !visited.insert(prefix.clone()) {
            continue;
        }
        let zgroup_key = if prefix.is_empty() {
            ZGROUP_KEY.to_string()
        } else {
            join_key(&prefix, ZGROUP_KEY)?
        };
        let zarray_key = if prefix.is_empty() {
            ZARRAY_KEY.to_string()
        } else {
            join_key(&prefix, ZARRAY_KEY)?
        };

        if let Some(raw_group) = store.get(&zgroup_key)? {
            let doc = parse_bounded_json(&raw_group, limits.max_metadata_bytes, &zgroup_key)?;
            meta.insert(zgroup_key, doc);
            let zattrs_key = if prefix.is_empty() {
                ZATTRS_KEY.to_string()
            } else {
                join_key(&prefix, ZATTRS_KEY)?
            };
            let attrs_doc = if let Some(raw_attrs) = store.get(&zattrs_key)? {
                let d = parse_bounded_json(&raw_attrs, limits.max_metadata_bytes, &zattrs_key)?;
                meta.insert(zattrs_key, d.clone());
                Some(d)
            } else {
                None
            };

            let mut children = BTreeSet::new();
            if let Some(attrs) = attrs_doc.as_ref().and_then(Value::as_object) {
                if let Some(ncz_group) = lookup_nczarr_group(attrs) {
                    for name in extract_string_list(ncz_group, &["arrays", "vars"]) {
                        children.insert(name);
                    }
                    for name in extract_string_list(ncz_group, &["groups"]) {
                        children.insert(name);
                    }
                }
            }
            if children.is_empty() {
                for key in store.list_prefix(&prefix)? {
                    let rel = if prefix.is_empty() {
                        key.as_str()
                    } else if let Some(r) = key.strip_prefix(&format!("{prefix}/")) {
                        r
                    } else {
                        continue;
                    };
                    if let Some((child, rest)) = rel.split_once('/') {
                        if rest == ZGROUP_KEY || rest == ZARRAY_KEY {
                            children.insert(child.to_string());
                        }
                    }
                }
            }
            for child in children {
                let next = child_path(&prefix, &child);
                queue.push(next);
            }
        } else if let Some(raw_arr) = store.get(&zarray_key)? {
            let doc = parse_bounded_json(&raw_arr, limits.max_metadata_bytes, &zarray_key)?;
            meta.insert(zarray_key, doc);
            let zattrs_key = if prefix.is_empty() {
                ZATTRS_KEY.to_string()
            } else {
                join_key(&prefix, ZATTRS_KEY)?
            };
            if let Some(raw_attrs) = store.get(&zattrs_key)? {
                let d = parse_bounded_json(&raw_attrs, limits.max_metadata_bytes, &zattrs_key)?;
                meta.insert(zattrs_key, d);
            }
        }
    }

    if !meta.contains_key(ZGROUP_KEY) {
        return Err(Error::InvalidMetadata("missing root '.zgroup'".into()));
    }
    build_hierarchy_from_map(&meta, registry)
}

fn build_hierarchy_from_map(
    meta: &Map<String, Value>,
    registry: &CodecRegistry,
) -> Result<V2Hierarchy> {
    let mut group_paths = BTreeSet::new();
    let mut array_paths = BTreeSet::new();
    for key in meta.keys() {
        if key == ZGROUP_KEY {
            group_paths.insert(String::new());
        } else if let Some(p) = key.strip_suffix(&format!("/{ZGROUP_KEY}")) {
            group_paths.insert(p.to_string());
        } else if key == ZARRAY_KEY {
            array_paths.insert(String::new());
        } else if let Some(p) = key.strip_suffix(&format!("/{ZARRAY_KEY}")) {
            array_paths.insert(p.to_string());
        }
    }

    let mut is_nczarr = false;
    let mut arrays = BTreeMap::new();
    for path in &array_paths {
        let zarray_key = if path.is_empty() {
            ZARRAY_KEY.to_string()
        } else {
            format!("{path}/{ZARRAY_KEY}")
        };
        let zattrs_key = if path.is_empty() {
            ZATTRS_KEY.to_string()
        } else {
            format!("{path}/{ZATTRS_KEY}")
        };
        let zarray = meta
            .get(&zarray_key)
            .ok_or_else(|| Error::InvalidMetadata(format!("missing '{zarray_key}'")))?;
        let zattrs = meta.get(&zattrs_key).and_then(Value::as_object);
        let arr_meta = parse_v2_array(path, zarray, zattrs, registry)?;
        if arr_meta.format == ZarrFormat::NczarrV2 {
            is_nczarr = true;
        }
        arrays.insert(path.clone(), arr_meta);
    }

    let mut groups = BTreeMap::new();
    for path in &group_paths {
        let zgroup_key = if path.is_empty() {
            ZGROUP_KEY.to_string()
        } else {
            format!("{path}/{ZGROUP_KEY}")
        };
        let zattrs_key = if path.is_empty() {
            ZATTRS_KEY.to_string()
        } else {
            format!("{path}/{ZATTRS_KEY}")
        };
        let zgroup = meta
            .get(&zgroup_key)
            .ok_or_else(|| Error::InvalidMetadata(format!("missing '{zgroup_key}'")))?;
        validate_zarr_v2_format(zgroup, &zgroup_key)?;
        let zattrs = meta.get(&zattrs_key).and_then(Value::as_object);

        let mut dims = Vec::new();
        let mut array_names = Vec::new();
        let mut child_group_names = Vec::new();
        let mut superblock_version = None;
        let mut group_is_nczarr = false;

        if let Some(attrs) = zattrs {
            if let Some(sb) = attrs
                .get("_nczarr_superblock")
                .or_else(|| attrs.get("_NCZARR_SUPERBLOCK"))
                .and_then(Value::as_object)
            {
                group_is_nczarr = true;
                superblock_version = sb
                    .get("version")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
            if let Some(ncg) = lookup_nczarr_group(attrs) {
                group_is_nczarr = true;
                dims = parse_nczarr_dims(ncg);
                array_names = extract_string_list(ncg, &["arrays", "vars"]);
                child_group_names = extract_string_list(ncg, &["groups"]);
            }
        }
        if group_is_nczarr {
            is_nczarr = true;
        }

        // Fill any children discovered via hierarchy keys when NCZarr group lists are absent.
        let prefix = if path.is_empty() {
            String::new()
        } else {
            format!("{path}/")
        };
        for ap in &array_paths {
            if ap == path {
                continue;
            }
            if let Some(rest) = ap.strip_prefix(&prefix) {
                if !rest.contains('/') && !array_names.iter().any(|n| n == rest) {
                    array_names.push(rest.to_string());
                }
            }
        }
        for gp in &group_paths {
            if gp == path {
                continue;
            }
            if let Some(rest) = gp.strip_prefix(&prefix) {
                if !rest.contains('/') && !child_group_names.iter().any(|n| n == rest) {
                    child_group_names.push(rest.to_string());
                }
            }
        }

        // Infer dimensions from `_ARRAY_DIMENSIONS` in pure Zarr v2 stores.
        if dims.is_empty() {
            let mut inferred = BTreeMap::<String, u64>::new();
            for name in &array_names {
                let ap = child_path(path, name);
                if let Some(arr) = arrays.get(&ap) {
                    if arr.is_scalar {
                        continue;
                    }
                    for (dim_name, &size) in arr.dim_names.iter().zip(arr.shape.iter()) {
                        inferred.entry(dim_name.clone()).or_insert(size);
                    }
                }
            }
            dims = inferred
                .into_iter()
                .map(|(name, size)| NcDimension {
                    name,
                    size,
                    is_unlimited: false,
                })
                .collect();
        }

        let attributes = zattrs.map(parse_user_attributes).unwrap_or_default();
        groups.insert(
            path.clone(),
            GroupMetadata {
                path: path.clone(),
                format: if group_is_nczarr {
                    ZarrFormat::NczarrV2
                } else {
                    ZarrFormat::ZarrV2
                },
                dimensions: dims,
                attributes,
                array_names,
                child_group_names,
                superblock_version,
            },
        );
    }

    let format = if is_nczarr {
        ZarrFormat::NczarrV2
    } else {
        ZarrFormat::ZarrV2
    };
    Ok(V2Hierarchy {
        groups,
        arrays,
        format,
    })
}

fn validate_zarr_v2_format(doc: &Value, label: &str) -> Result<()> {
    let fmt = doc
        .get("zarr_format")
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing integer 'zarr_format'")))?;
    if fmt != 2 {
        return Err(Error::InvalidMetadata(format!(
            "{label} has zarr_format {fmt}, expected 2"
        )));
    }
    Ok(())
}

fn parse_v2_array(
    path: &str,
    zarray: &Value,
    zattrs: Option<&Map<String, Value>>,
    registry: &CodecRegistry,
) -> Result<ArrayMetadata> {
    let label = if path.is_empty() {
        ZARRAY_KEY.to_string()
    } else {
        format!("{path}/{ZARRAY_KEY}")
    };
    validate_zarr_v2_format(zarray, &label)?;

    let shape = parse_u64_vec(zarray, "shape", &label)?;
    let chunk_shape = parse_u64_vec(zarray, "chunks", &label)?;
    if shape.len() != chunk_shape.len() {
        return Err(Error::InvalidShape(format!(
            "{label}: shape rank {} != chunks rank {}",
            shape.len(),
            chunk_shape.len()
        )));
    }
    if chunk_shape.contains(&0) {
        return Err(Error::InvalidShape(format!(
            "{label}: chunk extent must be positive"
        )));
    }
    let dtype_str = zarray
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing string 'dtype'")))?;
    let (dtype, endian) = ZarrDType::parse_v2(dtype_str)?;
    let order = match zarray.get("order").and_then(Value::as_str).unwrap_or("C") {
        "C" => ArrayOrder::C,
        "F" => ArrayOrder::F,
        other => {
            return Err(Error::InvalidMetadata(format!(
                "{label}: unsupported order '{other}'"
            )));
        }
    };
    let separator = match zarray
        .get("dimension_separator")
        .and_then(Value::as_str)
        .unwrap_or(".")
    {
        "." => '.',
        "/" => '/',
        other => {
            return Err(Error::InvalidMetadata(format!(
                "{label}: unsupported dimension_separator '{other}'"
            )));
        }
    };
    let fill_value = match zarray.get("fill_value") {
        Some(v) => dtype.decode_fill_value(v)?,
        None => vec![0u8; dtype.byte_size()],
    };

    if matches!(dtype, ZarrDType::FixedString(_)) && endian == Endian::Big {
        return Err(Error::UnsupportedType(format!(
            "{label}: big-endian fixed Unicode string dtype is not supported"
        )));
    }
    let mut codecs = Vec::new();
    if crate::metadata::needs_endian_codec(&dtype, endian) {
        codecs.push(CodecSpec::Bytes { endian });
    }
    if let Some(filters) = zarray.get("filters").and_then(Value::as_array) {
        for f in filters {
            if !f.is_null() {
                codecs.push(CodecSpec::from_v2_json(f, registry)?);
            }
        }
    }
    if let Some(comp) = zarray.get("compressor") {
        if !comp.is_null() {
            codecs.push(CodecSpec::from_v2_json(comp, registry)?);
        }
    }

    let mut is_nczarr = false;
    let mut is_scalar = shape.is_empty();
    let mut dim_names = Vec::new();
    let mut attributes = Vec::new();
    let mut raw_attributes = BTreeMap::new();

    if let Some(attrs) = zattrs {
        if let Some(nca) = attrs
            .get("_nczarr_array")
            .or_else(|| attrs.get("_NCZARR_ARRAY"))
            .and_then(Value::as_object)
        {
            is_nczarr = true;
            is_scalar = is_scalar
                || nca
                    .get("scalar")
                    .and_then(Value::as_u64)
                    .is_some_and(|v| v != 0)
                || nca.get("scalar").and_then(Value::as_bool).unwrap_or(false);
            let refs = extract_string_list(nca, &["dimension_references", "dimrefs"]);
            if !refs.is_empty() {
                dim_names = refs
                    .into_iter()
                    .map(|r| r.rsplit('/').next().unwrap_or(&r).to_string())
                    .collect();
            }
        }
        if dim_names.is_empty() && !is_scalar {
            if let Some(arr) = attrs.get("_ARRAY_DIMENSIONS").and_then(Value::as_array) {
                dim_names = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
            }
        }
        attributes = parse_user_attributes(attrs);
        for (k, v) in attrs {
            raw_attributes.insert(k.clone(), v.clone());
        }
    }

    Ok(ArrayMetadata {
        path: path.to_string(),
        format: if is_nczarr {
            ZarrFormat::NczarrV2
        } else {
            ZarrFormat::ZarrV2
        },
        shape,
        chunk_shape,
        dtype,
        endian,
        order,
        fill_value,
        key_encoding: ChunkKeyEncoding::V2 { separator },
        codecs,
        sharding: None,
        dim_names,
        is_scalar,
        attributes,
        raw_attributes,
    })
}

fn lookup_nczarr_group(attrs: &Map<String, Value>) -> Option<&Map<String, Value>> {
    attrs
        .get("_nczarr_group")
        .or_else(|| attrs.get("_NCZARR_GROUP"))
        .and_then(Value::as_object)
}

fn extract_string_list(obj: &Map<String, Value>, keys: &[&str]) -> Vec<String> {
    for &key in keys {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            return arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
        }
    }
    Vec::new()
}

fn parse_nczarr_dims(ncg: &Map<String, Value>) -> Vec<NcDimension> {
    let Some(dims_obj) = ncg
        .get("dimensions")
        .or_else(|| ncg.get("dims"))
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    let mut dims = Vec::with_capacity(dims_obj.len());
    for (name, spec) in dims_obj {
        let (size, is_unlimited) = if let Some(n) = spec.as_u64() {
            (n, false)
        } else if let Some(o) = spec.as_object() {
            let size = o.get("size").and_then(Value::as_u64).unwrap_or(0);
            let unlim = o
                .get("unlimited")
                .and_then(Value::as_u64)
                .is_some_and(|v| v != 0)
                || o.get("unlimited").and_then(Value::as_bool).unwrap_or(false);
            (size, unlim)
        } else {
            (0, false)
        };
        dims.push(NcDimension {
            name: name.clone(),
            size,
            is_unlimited,
        });
    }
    dims
}

fn parse_u64_vec(doc: &Value, field: &str, label: &str) -> Result<Vec<u64>> {
    let arr = doc
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing array '{field}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let n = v.as_u64().ok_or_else(|| {
            Error::InvalidMetadata(format!("{label} '{field}' entry must be non-negative int"))
        })?;
        out.push(n);
    }
    Ok(out)
}

fn is_internal_nczarr_attr(name: &str) -> bool {
    matches!(
        name,
        "_NCProperties"
            | "_ARRAY_DIMENSIONS"
            | "_nczarr_superblock"
            | "_NCZARR_SUPERBLOCK"
            | "_nczarr_group"
            | "_NCZARR_GROUP"
            | "_nczarr_array"
            | "_NCZARR_ARRAY"
            | "_nczarr_attr"
            | "_NCZARR_ATTR"
    )
}

fn parse_user_attributes(attrs: &Map<String, Value>) -> Vec<NcAttribute> {
    let types = attrs
        .get("_nczarr_attr")
        .or_else(|| attrs.get("_NCZARR_ATTR"))
        .and_then(Value::as_object)
        .and_then(|o| o.get("types"))
        .and_then(Value::as_object);
    let mut out = Vec::new();
    for (k, v) in attrs {
        if is_internal_nczarr_attr(k) {
            continue;
        }
        let hint = types.and_then(|t| t.get(k)).and_then(Value::as_str);
        out.push(NcAttribute {
            name: k.clone(),
            value: json_to_nc_attr(v, hint),
        });
    }
    out
}

/// Build `.zgroup` JSON object.
pub fn encode_zgroup() -> Value {
    json!({ "zarr_format": 2 })
}

/// Build `.zarray` JSON object.
pub fn encode_zarray(meta: &ArrayMetadata) -> Result<Value> {
    let separator = match meta.key_encoding {
        ChunkKeyEncoding::V2 { separator } => separator.to_string(),
        ChunkKeyEncoding::V3Default { separator } => separator.to_string(),
    };
    let mut filters = Vec::new();
    let mut compressor = Value::Null;
    for codec in &meta.codecs {
        match codec {
            CodecSpec::Bytes { .. } => {}
            CodecSpec::Shuffle { .. }
            | CodecSpec::Fletcher32
            | CodecSpec::VLenUtf8
            | CodecSpec::Custom { .. } => {
                if !compressor.is_null() {
                    return Err(Error::UnsupportedCodec(format!(
                        "Zarr v2 .zarray cannot place filter {codec:?} after compressor"
                    )));
                }
                filters.push(codec.to_v2_json()?);
            }
            CodecSpec::Zlib { .. }
            | CodecSpec::Gzip { .. }
            | CodecSpec::Zstd { .. }
            | CodecSpec::Lz4 { .. }
            | CodecSpec::Blosc { .. } => {
                if !compressor.is_null() {
                    return Err(Error::UnsupportedCodec(
                        "Zarr v2 .zarray supports at most one compressor".into(),
                    ));
                }
                compressor = codec.to_v2_json()?;
            }
            other => {
                return Err(Error::UnsupportedCodec(format!(
                    "codec {other:?} is not supported in Zarr v2 .zarray"
                )));
            }
        }
    }
    let filters_val = if filters.is_empty() {
        Value::Null
    } else {
        Value::Array(filters)
    };
    let order = match meta.order {
        ArrayOrder::C => "C",
        ArrayOrder::F => "F",
    };
    Ok(json!({
        "zarr_format": 2,
        "shape": meta.shape,
        "chunks": meta.chunk_shape,
        "dtype": meta.dtype.to_v2_str(meta.endian),
        "fill_value": meta.dtype.encode_fill_value(&meta.fill_value),
        "order": order,
        "compressor": compressor,
        "filters": filters_val,
        "dimension_separator": separator,
    }))
}

/// Build group `.zattrs` JSON (emits `libnetcdf 4.10.0`-compatible `_nczarr_*` keys when `nczarr`).
pub fn encode_group_zattrs(group: &GroupMetadata, is_root: bool, nczarr: bool) -> Value {
    let mut obj = Map::new();
    let mut types = Map::new();
    for attr in &group.attributes {
        let (val, tag) = nc_attr_to_json(&attr.value);
        obj.insert(attr.name.clone(), val);
        types.insert(attr.name.clone(), Value::String(tag.to_string()));
    }
    if nczarr {
        if is_root {
            obj.insert(
                "_NCProperties".to_string(),
                Value::String(NC_PROPERTIES_VALUE.to_string()),
            );
            types.insert(
                "_NCProperties".to_string(),
                Value::String(">S1".to_string()),
            );
            obj.insert(
                "_nczarr_superblock".to_string(),
                json!({ "version": NCZARR_VERSION }),
            );
            types.insert(
                "_nczarr_superblock".to_string(),
                Value::String("|J0".to_string()),
            );
        }
        let mut dims_map = Map::new();
        for dim in &group.dimensions {
            if dim.is_unlimited {
                dims_map.insert(
                    dim.name.clone(),
                    json!({ "size": dim.size, "unlimited": 1 }),
                );
            } else {
                dims_map.insert(dim.name.clone(), json!(dim.size));
            }
        }
        obj.insert(
            "_nczarr_group".to_string(),
            json!({
                "dimensions": dims_map,
                "arrays": group.array_names,
                "groups": group.child_group_names,
            }),
        );
        types.insert(
            "_nczarr_group".to_string(),
            Value::String("|J0".to_string()),
        );
        types.insert("_nczarr_attr".to_string(), Value::String("|J0".to_string()));
        obj.insert("_nczarr_attr".to_string(), json!({ "types": types }));
    }
    Value::Object(obj)
}

/// Build array `.zattrs` JSON (always emits `_ARRAY_DIMENSIONS` for `xarray` parity).
pub fn encode_array_zattrs(meta: &ArrayMetadata, dim_refs: &[String], nczarr: bool) -> Value {
    let mut obj = Map::new();
    let mut types = Map::new();
    for attr in &meta.attributes {
        let (val, tag) = nc_attr_to_json(&attr.value);
        obj.insert(attr.name.clone(), val);
        types.insert(attr.name.clone(), Value::String(tag.to_string()));
    }
    if meta.is_scalar {
        if nczarr {
            obj.insert("_ARRAY_DIMENSIONS".to_string(), json!(["_scalar_"]));
        } else {
            obj.insert("_ARRAY_DIMENSIONS".to_string(), json!([]));
        }
    } else {
        obj.insert("_ARRAY_DIMENSIONS".to_string(), json!(meta.dim_names));
    }
    if nczarr {
        let mut nca = Map::new();
        nca.insert("dimension_references".to_string(), json!(dim_refs));
        nca.insert("storage".to_string(), Value::String("chunked".to_string()));
        if meta.is_scalar {
            nca.insert("scalar".to_string(), json!(1));
        }
        obj.insert("_nczarr_array".to_string(), Value::Object(nca));
        types.insert(
            "_nczarr_array".to_string(),
            Value::String("|J0".to_string()),
        );
        types.insert("_nczarr_attr".to_string(), Value::String("|J0".to_string()));
        obj.insert("_nczarr_attr".to_string(), json!({ "types": types }));
    }
    Value::Object(obj)
}

/// Build a consolidated `.zmetadata` document (`zarr_consolidated_format: 1`).
pub fn encode_consolidated_metadata(entries: &BTreeMap<String, Value>) -> Value {
    let mut map = Map::new();
    for (k, v) in entries {
        map.insert(k.clone(), v.clone());
    }
    json!({
        "zarr_consolidated_format": 1,
        "metadata": map,
    })
}
