//! Zarr v3 (`zarr.json`) metadata parser and serializer, including `sharding_indexed`.

use crate::codec::{CodecLimits, CodecRegistry, CodecSpec};
use crate::dtype::{json_to_nc_attr, nc_attr_to_json, Endian, ZarrDType};
use crate::error::{Error, Result};
use crate::key::join_key;
use crate::metadata::{
    child_path, parse_bounded_json, ArrayMetadata, ArrayOrder, ChunkKeyEncoding, GroupMetadata,
    ZarrFormat,
};
use crate::sharding::ShardingConfig;
use crate::store::ZarrStore;
use netcdf_core::{NcAttribute, NcDimension};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const ZARR_JSON_KEY: &str = "zarr.json";

/// Result of parsing a Zarr v3 hierarchy.
#[derive(Debug, Clone)]
pub struct V3Hierarchy {
    pub groups: BTreeMap<String, GroupMetadata>,
    pub arrays: BTreeMap<String, ArrayMetadata>,
}

/// Load a Zarr v3 hierarchy from `store`, using root `consolidated_metadata` when available.
pub fn load_hierarchy_from_store(
    store: &dyn ZarrStore,
    root_bytes: &[u8],
    limits: &CodecLimits,
    registry: &CodecRegistry,
) -> Result<V3Hierarchy> {
    let root_doc = parse_bounded_json(root_bytes, limits.max_metadata_bytes, ZARR_JSON_KEY)?;
    let mut node_docs = BTreeMap::<String, Value>::new();
    node_docs.insert(String::new(), root_doc.clone());

    if let Some(cons) = root_doc
        .get("consolidated_metadata")
        .and_then(|c| c.get("metadata"))
        .and_then(Value::as_object)
    {
        for (rel_path, doc) in cons {
            let norm = rel_path.trim_matches('/').to_string();
            node_docs.insert(norm, doc.clone());
        }
    } else {
        for key in store.list_prefix("")? {
            if key == ZARR_JSON_KEY {
                continue;
            }
            if let Some(path) = key.strip_suffix(&format!("/{ZARR_JSON_KEY}")) {
                if let Some(raw) = store.get(&key)? {
                    let doc = parse_bounded_json(&raw, limits.max_metadata_bytes, &key)?;
                    node_docs.insert(path.to_string(), doc);
                }
            }
        }
    }

    let mut groups = BTreeMap::new();
    let mut arrays = BTreeMap::new();
    let mut group_paths = BTreeSet::new();
    let mut array_paths = BTreeSet::new();

    for (path, doc) in &node_docs {
        let label = if path.is_empty() {
            ZARR_JSON_KEY.to_string()
        } else {
            join_key(path, ZARR_JSON_KEY)?
        };
        let zfmt = doc
            .get("zarr_format")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing 'zarr_format'")))?;
        if zfmt != 3 {
            return Err(Error::InvalidMetadata(format!(
                "{label} has zarr_format {zfmt}, expected 3"
            )));
        }
        let node_type = doc
            .get("node_type")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing 'node_type'")))?;
        match node_type {
            "group" => {
                group_paths.insert(path.clone());
            }
            "array" => {
                array_paths.insert(path.clone());
                arrays.insert(path.clone(), parse_v3_array(path, doc, &label, registry)?);
            }
            other => {
                return Err(Error::InvalidMetadata(format!(
                    "{label}: unsupported node_type '{other}'"
                )));
            }
        }
    }

    for path in &group_paths {
        let doc = &node_docs[path];
        let prefix = if path.is_empty() {
            String::new()
        } else {
            format!("{path}/")
        };
        let mut array_names = Vec::new();
        let mut child_group_names = Vec::new();
        for ap in &array_paths {
            if let Some(rest) = ap.strip_prefix(&prefix) {
                if !rest.contains('/') && !rest.is_empty() {
                    array_names.push(rest.to_string());
                }
            }
        }
        for gp in &group_paths {
            if gp == path {
                continue;
            }
            if let Some(rest) = gp.strip_prefix(&prefix) {
                if !rest.contains('/') && !rest.is_empty() {
                    child_group_names.push(rest.to_string());
                }
            }
        }

        let mut inferred = BTreeMap::<String, u64>::new();
        for name in &array_names {
            let ap = child_path(path, name);
            if let Some(arr) = arrays.get(&ap) {
                for (dn, &sz) in arr.dim_names.iter().zip(arr.shape.iter()) {
                    inferred.entry(dn.clone()).or_insert(sz);
                }
            }
        }
        let dimensions = inferred
            .into_iter()
            .map(|(name, size)| NcDimension {
                name,
                size,
                is_unlimited: false,
            })
            .collect();
        let attributes = doc
            .get("attributes")
            .and_then(Value::as_object)
            .map(parse_v3_attributes)
            .unwrap_or_default();

        groups.insert(
            path.clone(),
            GroupMetadata {
                path: path.clone(),
                format: ZarrFormat::ZarrV3,
                dimensions,
                attributes,
                array_names,
                child_group_names,
                superblock_version: None,
            },
        );
    }

    Ok(V3Hierarchy { groups, arrays })
}

fn parse_v3_array(
    path: &str,
    doc: &Value,
    label: &str,
    registry: &CodecRegistry,
) -> Result<ArrayMetadata> {
    let shape_arr = doc
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing 'shape'")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for v in shape_arr {
        shape.push(v.as_u64().ok_or_else(|| {
            Error::InvalidMetadata(format!("{label}: shape entry must be non-negative int"))
        })?);
    }

    let dtype_str = doc
        .get("data_type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing 'data_type'")))?;
    let dtype = ZarrDType::parse_v3(dtype_str)?;

    let chunk_grid = doc
        .get("chunk_grid")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::InvalidMetadata(format!("{label} missing 'chunk_grid'")))?;
    if chunk_grid.get("name").and_then(Value::as_str) != Some("regular") {
        return Err(Error::InvalidMetadata(format!(
            "{label}: only 'regular' chunk_grid is supported"
        )));
    }
    let chunk_arr = chunk_grid
        .get("configuration")
        .and_then(|c| c.get("chunk_shape"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::InvalidMetadata(format!(
                "{label} missing chunk_grid.configuration.chunk_shape"
            ))
        })?;
    let mut chunk_shape = Vec::with_capacity(chunk_arr.len());
    for v in chunk_arr {
        let d = v.as_u64().filter(|&n| n > 0).ok_or_else(|| {
            Error::InvalidMetadata(format!(
                "{label}: chunk_shape entries must be positive ints"
            ))
        })?;
        chunk_shape.push(d);
    }
    if shape.len() != chunk_shape.len() {
        return Err(Error::InvalidShape(format!(
            "{label}: shape rank {} != chunk_shape rank {}",
            shape.len(),
            chunk_shape.len()
        )));
    }

    let key_encoding = if let Some(enc) = doc.get("chunk_key_encoding").and_then(Value::as_object) {
        let name = enc.get("name").and_then(Value::as_str).unwrap_or("default");
        let sep_str = enc
            .get("configuration")
            .and_then(|c| c.get("separator"))
            .and_then(Value::as_str)
            .unwrap_or(if name == "v2" { "." } else { "/" });
        let sep = match sep_str {
            "/" => '/',
            "." => '.',
            other => {
                return Err(Error::InvalidMetadata(format!(
                    "{label}: unsupported chunk_key_encoding separator '{other}'"
                )));
            }
        };
        match name {
            "default" => ChunkKeyEncoding::V3Default { separator: sep },
            "v2" => ChunkKeyEncoding::V2 { separator: sep },
            other => {
                return Err(Error::InvalidMetadata(format!(
                    "{label}: unsupported chunk_key_encoding '{other}'"
                )));
            }
        }
    } else {
        ChunkKeyEncoding::V3Default { separator: '/' }
    };

    let fill_value = match doc.get("fill_value") {
        Some(v) => dtype.decode_fill_value(v)?,
        None => vec![0u8; dtype.byte_size()],
    };

    let mut pre_codecs = Vec::new();
    let mut post_codecs = Vec::new();
    let mut sharding = None;
    let mut seen_bytes = false;
    let mut endian = Endian::Little;
    if let Some(arr) = doc.get("codecs").and_then(Value::as_array) {
        for item in arr {
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            if name == "sharding_indexed" {
                if sharding.is_some() {
                    return Err(Error::InvalidMetadata(format!(
                        "{label}: duplicate 'sharding_indexed' codec"
                    )));
                }
                if seen_bytes
                    || pre_codecs
                        .iter()
                        .any(|c| !matches!(c, CodecSpec::Transpose { .. }))
                {
                    return Err(Error::InvalidMetadata(format!(
                        "{label}: only array-to-array codecs may precede 'sharding_indexed'"
                    )));
                }
                let cfg = item.get("configuration").unwrap_or(&Value::Null);
                let parsed = ShardingConfig::from_v3_json(cfg, registry)?;
                if let Some(CodecSpec::Bytes { endian: e }) = parsed
                    .codecs
                    .iter()
                    .find(|c| matches!(c, CodecSpec::Bytes { .. }))
                {
                    endian = *e;
                }
                sharding = Some(parsed);
            } else {
                let spec = CodecSpec::from_v3_json_with_ndim(item, Some(shape.len()), registry)?;
                if sharding.is_some() {
                    if matches!(spec, CodecSpec::Transpose { .. } | CodecSpec::Bytes { .. }) {
                        return Err(Error::InvalidMetadata(format!(
                            "{label}: array codec '{name}' cannot follow 'sharding_indexed'"
                        )));
                    }
                    post_codecs.push(spec);
                } else {
                    if let CodecSpec::Bytes { endian: e } = spec {
                        endian = e;
                        seen_bytes = true;
                    } else if !matches!(spec, CodecSpec::Transpose { .. }) {
                        seen_bytes = true;
                    }
                    pre_codecs.push(spec);
                }
            }
        }
    }
    pre_codecs.extend(post_codecs);
    let codecs = pre_codecs;

    let dim_names = doc
        .get("dimension_names")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("dim_{i}"))
                })
                .collect()
        })
        .unwrap_or_default();

    let mut raw_attributes = BTreeMap::new();
    let attributes = if let Some(attrs) = doc.get("attributes").and_then(Value::as_object) {
        for (k, v) in attrs {
            raw_attributes.insert(k.clone(), v.clone());
        }
        parse_v3_attributes(attrs)
    } else {
        Vec::new()
    };

    let is_scalar = shape.is_empty();
    let order = if shape.len() > 1
        && codecs.iter().any(|c| {
            matches!(
                c,
                CodecSpec::Transpose { order } if order.len() == shape.len() && order.iter().copied().eq((0..shape.len()).rev())
            )
        }) {
        ArrayOrder::F
    } else {
        ArrayOrder::C
    };
    Ok(ArrayMetadata {
        path: path.to_string(),
        format: ZarrFormat::ZarrV3,
        shape,
        chunk_shape,
        dtype,
        endian,
        order,
        fill_value,
        key_encoding,
        codecs,
        sharding,
        dim_names,
        is_scalar,
        attributes,
        raw_attributes,
    })
}

fn parse_v3_attributes(attrs: &Map<String, Value>) -> Vec<NcAttribute> {
    attrs
        .iter()
        .map(|(k, v)| NcAttribute {
            name: k.clone(),
            value: json_to_nc_attr(v, None),
        })
        .collect()
}

/// Encode a Zarr v3 group `zarr.json` document.
pub fn encode_group_json(group: &GroupMetadata) -> Value {
    let mut attrs = Map::new();
    for a in &group.attributes {
        let (v, _) = nc_attr_to_json(&a.value);
        attrs.insert(a.name.clone(), v);
    }
    json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": attrs,
    })
}

/// Encode a Zarr v3 array `zarr.json` document (supports optional `sharding_indexed`).
pub fn encode_array_json(meta: &ArrayMetadata) -> Result<Value> {
    let has_serializer = meta
        .codecs
        .iter()
        .any(|c| matches!(c, CodecSpec::Bytes { .. } | CodecSpec::VLenUtf8));
    let has_transpose = meta
        .codecs
        .iter()
        .any(|c| matches!(c, CodecSpec::Transpose { .. }));
    let synthesized_transpose =
        (meta.order == ArrayOrder::F && meta.shape.len() > 1 && !has_transpose)
            .then(|| {
                CodecSpec::Transpose {
                    order: (0..meta.shape.len()).rev().collect(),
                }
                .to_v3_json()
            })
            .transpose()?;
    let middle = if let Some(shard) = &meta.sharding {
        Some(shard.to_v3_json()?)
    } else if !has_serializer {
        let default_serializer = if meta.dtype == ZarrDType::VLenString {
            CodecSpec::VLenUtf8
        } else {
            CodecSpec::Bytes {
                endian: meta.endian,
            }
        };
        Some(default_serializer.to_v3_json()?)
    } else {
        None
    };
    let codecs_val: Vec<Value> = if let Some(mid_codec) = middle {
        let extra = usize::from(synthesized_transpose.is_some());
        let mut out = Vec::with_capacity(meta.codecs.len() + 1 + extra);
        if let Some(tr) = synthesized_transpose {
            out.push(tr);
        }
        for c in &meta.codecs {
            if matches!(c, CodecSpec::Transpose { .. }) {
                out.push(c.to_v3_json()?);
            }
        }
        out.push(mid_codec);
        for c in &meta.codecs {
            if !matches!(c, CodecSpec::Transpose { .. }) {
                out.push(c.to_v3_json()?);
            }
        }
        out
    } else {
        let mut out =
            Vec::with_capacity(meta.codecs.len() + usize::from(synthesized_transpose.is_some()));
        if let Some(tr) = synthesized_transpose {
            out.push(tr);
        }
        for c in &meta.codecs {
            out.push(c.to_v3_json()?);
        }
        out
    };

    let (enc_name, sep) = match &meta.key_encoding {
        ChunkKeyEncoding::V2 { separator } => ("v2", separator.to_string()),
        ChunkKeyEncoding::V3Default { separator } => ("default", separator.to_string()),
    };

    let mut attrs = Map::new();
    for a in &meta.attributes {
        let (v, _) = nc_attr_to_json(&a.value);
        attrs.insert(a.name.clone(), v);
    }

    let mut doc = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": meta.shape,
        "data_type": meta.dtype.to_v3_str()?,
        "chunk_grid": {
            "name": "regular",
            "configuration": {
                "chunk_shape": meta.chunk_shape,
            }
        },
        "chunk_key_encoding": {
            "name": enc_name,
            "configuration": {
                "separator": sep,
            }
        },
        "fill_value": meta.dtype.encode_fill_value(&meta.fill_value),
        "codecs": codecs_val,
        "attributes": attrs,
        "storage_transformers": [],
    });
    if !meta.dim_names.is_empty() {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("dimension_names".to_string(), json!(meta.dim_names));
        }
    }
    Ok(doc)
}
