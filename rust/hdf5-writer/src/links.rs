//! Explicit HDF5 group link builders, reference-dataset target descriptors,
//! and Link Message v1 / Object Reference Count / Region Selection wire
//! encoders.

use crate::{size_width_for, validate_name, write_uvar, Error, HeapLayout, Result};

/// HDF5 Object Header Reference Count message type (`H5O_REFCOUNT_ID`).
pub(crate) const MSG_REF_COUNT: u8 = 0x16;

/// Link type byte for soft (symbolic) links in Link Message v1.
const LINK_TYPE_SOFT: u8 = 1;

/// Link type byte for external file links in Link Message v1.
const LINK_TYPE_EXTERNAL: u8 = 64;

/// HDF5 selection type tag for point selections (`H5S_SEL_POINTS`).
const SEL_TYPE_POINTS: u32 = 1;

/// HDF5 selection type tag for hyperslab selections (`H5S_SEL_HYPERSLABS`).
const SEL_TYPE_HYPERSLABS: u32 = 2;

/// Definition of an explicit HDF5 link emitted into a group's object header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkBuilder {
    /// Additional hard link referencing an existing dataset, committed
    /// datatype, or group within the same file.
    Hard {
        link_path: String,
        target_path: String,
    },
    /// Soft (symbolic) link storing an arbitrary internal HDF5 path string.
    Soft {
        link_path: String,
        target_path: String,
    },
    /// External link pointing to `object_path` inside another HDF5 file.
    External {
        link_path: String,
        file_path: String,
        object_path: String,
    },
}

impl LinkBuilder {
    /// Construct a hard link from `link_path` to an existing object at `target_path`.
    pub fn hard(link_path: impl Into<String>, target_path: impl Into<String>) -> Self {
        Self::Hard {
            link_path: link_path.into(),
            target_path: target_path.into(),
        }
    }

    /// Construct a soft link from `link_path` storing `target_path`.
    pub fn soft(link_path: impl Into<String>, target_path: impl Into<String>) -> Self {
        Self::Soft {
            link_path: link_path.into(),
            target_path: target_path.into(),
        }
    }

    /// Construct an external link from `link_path` to `file_path:object_path`.
    pub fn external(
        link_path: impl Into<String>,
        file_path: impl Into<String>,
        object_path: impl Into<String>,
    ) -> Self {
        Self::External {
            link_path: link_path.into(),
            file_path: file_path.into(),
            object_path: object_path.into(),
        }
    }

    /// Path of the link entry itself within the HDF5 hierarchy.
    pub fn link_path(&self) -> &str {
        match self {
            Self::Hard { link_path, .. }
            | Self::Soft { link_path, .. }
            | Self::External { link_path, .. } => link_path,
        }
    }

    /// Validate link path syntax and target payload invariants.
    pub fn validate(&self) -> Result<()> {
        validate_name(self.link_path())?;
        match self {
            Self::Hard {
                link_path,
                target_path,
            } => {
                validate_name(target_path)?;
                if link_path == target_path {
                    return Err(Error::InvalidDefinition(format!(
                        "hard link '{link_path}' cannot target itself"
                    )));
                }
            }
            Self::Soft {
                link_path,
                target_path,
            } => {
                validate_link_value(link_path, "soft link target", target_path)?;
            }
            Self::External {
                link_path,
                file_path,
                object_path,
            } => {
                validate_link_value(link_path, "external link file_path", file_path)?;
                validate_link_value(link_path, "external link object_path", object_path)?;
            }
        }
        Ok(())
    }
}

fn validate_link_value(link_path: &str, field: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "link '{link_path}' {field} must be non-empty"
        )));
    }
    if value.as_bytes().contains(&0) {
        return Err(Error::InvalidDefinition(format!(
            "link '{link_path}' {field} cannot contain NUL bytes"
        )));
    }
    Ok(())
}

/// Selection geometry stored inside an `H5R_DATASET_REGION` reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionSelection {
    /// Explicit list of element coordinates (`[point][dim]`).
    Points(Vec<Vec<u64>>),
    /// Single contiguous hyperslab block described by `start` and `count`.
    Hyperslab { start: Vec<u64>, count: Vec<u64> },
}

/// Target dataset path and dataspace selection for one `H5R_DATASET_REGION` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionReferenceTarget {
    pub dataset: String,
    pub selection: RegionSelection,
}

impl RegionReferenceTarget {
    /// Construct a point-selection region reference.
    pub fn points(dataset: impl Into<String>, points: Vec<Vec<u64>>) -> Self {
        Self {
            dataset: dataset.into(),
            selection: RegionSelection::Points(points),
        }
    }

    /// Construct a single-block hyperslab region reference.
    pub fn hyperslab(dataset: impl Into<String>, start: Vec<u64>, count: Vec<u64>) -> Self {
        Self {
            dataset: dataset.into(),
            selection: RegionSelection::Hyperslab { start, count },
        }
    }

    /// Validate dataset name and selection coordinates before address planning.
    pub(crate) fn validate(&self) -> Result<()> {
        validate_name(&self.dataset)?;
        match &self.selection {
            RegionSelection::Points(points) => {
                let first = points.first().ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "region reference to '{}' requires at least one point",
                        self.dataset
                    ))
                })?;
                if first.is_empty() {
                    return Err(Error::InvalidDefinition(format!(
                        "region reference to '{}' requires non-zero rank",
                        self.dataset
                    )));
                }
                let rank = first.len();
                for pt in points {
                    if pt.len() != rank {
                        return Err(Error::InvalidDefinition(format!(
                            "region reference to '{}' point rank mismatch: expected {rank}, got {}",
                            self.dataset,
                            pt.len()
                        )));
                    }
                    for &coord in pt {
                        to_u32_coord(coord, &self.dataset)?;
                    }
                }
            }
            RegionSelection::Hyperslab { start, count } => {
                if start.is_empty() || start.len() != count.len() {
                    return Err(Error::InvalidDefinition(format!(
                        "region reference to '{}' hyperslab start/count must be non-empty and equal rank",
                        self.dataset
                    )));
                }
                for (&s, &c) in start.iter().zip(count) {
                    if c == 0 {
                        return Err(Error::InvalidDefinition(format!(
                            "region reference to '{}' hyperslab count must be non-zero",
                            self.dataset
                        )));
                    }
                    let end = s
                        .checked_add(c - 1)
                        .ok_or_else(|| Error::InvalidDefinition("hyperslab end overflow".into()))?;
                    to_u32_coord(s, &self.dataset)?;
                    to_u32_coord(end, &self.dataset)?;
                }
            }
        }
        Ok(())
    }
}

fn to_u32_coord(value: u64, dataset: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        Error::UnsupportedFeature(format!(
            "region reference to '{dataset}' coordinate {value} exceeds u32 selection encoding v1"
        ))
    })
}

/// Encode an HDF5 v2 Object Header Reference Count message (`0x0016`).
pub(crate) fn encode_ref_count_message(ref_count: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(5);
    bytes.push(0); // version 0
    bytes.extend_from_slice(&ref_count.to_le_bytes());
    bytes
}

fn encode_link_prefix(
    name: &str,
    link_type: Option<u8>,
    creation_order: Option<u64>,
) -> Result<Vec<u8>> {
    let name_bytes = name.as_bytes();
    let (name_len_flag, name_len_width) = size_width_for(name_bytes.len() as u64)?;
    let utf8_flag = if name.is_ascii() { 0 } else { 0x10 };
    let co_flag = if creation_order.is_some() { 0x04 } else { 0 };
    let type_flag = if link_type.is_some() { 0x08 } else { 0 };
    let mut bytes = Vec::new();
    bytes.push(1); // Link Message version 1
    bytes.push(name_len_flag | utf8_flag | co_flag | type_flag);
    if let Some(t) = link_type {
        bytes.push(t);
    }
    if let Some(co) = creation_order {
        bytes.extend_from_slice(&co.to_le_bytes());
    }
    if utf8_flag != 0 {
        bytes.push(1); // UTF-8
    }
    write_uvar(name_bytes.len() as u64, name_len_width, &mut bytes);
    bytes.extend_from_slice(name_bytes);
    Ok(bytes)
}

/// Encode a Link Message v1 Hard Link (type 0 omitted per standard form).
pub(crate) fn encode_hard_link_message_with_order(
    name: &str,
    address: u64,
    creation_order: Option<u64>,
) -> Result<Vec<u8>> {
    let mut bytes = encode_link_prefix(name, None, creation_order)?;
    bytes.extend_from_slice(&address.to_le_bytes());
    Ok(bytes)
}

/// Encode a Link Message v1 Soft Link (type 1).
pub(crate) fn encode_soft_link_message_with_order(
    name: &str,
    target_path: &str,
    creation_order: Option<u64>,
) -> Result<Vec<u8>> {
    let val = target_path.as_bytes();
    let val_len = u16::try_from(val.len()).map_err(|_| {
        Error::UnsupportedFeature(format!(
            "soft link '{name}' target exceeds u16 length capacity"
        ))
    })?;
    let mut bytes = encode_link_prefix(name, Some(LINK_TYPE_SOFT), creation_order)?;
    bytes.extend_from_slice(&val_len.to_le_bytes());
    bytes.extend_from_slice(val);
    Ok(bytes)
}

/// Encode a Link Message v1 External Link (type 64).
pub(crate) fn encode_external_link_message_with_order(
    name: &str,
    file_path: &str,
    object_path: &str,
    creation_order: Option<u64>,
) -> Result<Vec<u8>> {
    let info_len = 1usize
        .checked_add(file_path.len())
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_add(object_path.len()))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| Error::InvalidDefinition("external link payload overflow".into()))?;
    let info_len_u16 = u16::try_from(info_len).map_err(|_| {
        Error::UnsupportedFeature(format!(
            "external link '{name}' info exceeds u16 length capacity"
        ))
    })?;
    let mut bytes = encode_link_prefix(name, Some(LINK_TYPE_EXTERNAL), creation_order)?;
    bytes.extend_from_slice(&info_len_u16.to_le_bytes());
    bytes.push(0); // external link version 0, flags 0
    bytes.extend_from_slice(file_path.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(object_path.as_bytes());
    bytes.push(0);
    Ok(bytes)
}

/// Serialize one `H5R_DATASET_REGION` global-heap object payload matching
/// `libhdf5`'s `H5S_SEL_VERSION_1` little-endian encoding.
pub(crate) fn encode_region_reference_object(
    target_address: u64,
    target: &RegionReferenceTarget,
) -> Result<Vec<u8>> {
    target.validate()?;
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(&target_address.to_le_bytes());
    match &target.selection {
        RegionSelection::Points(points) => {
            let rank = points[0].len();
            let count_u32 = u32::try_from(points.len())
                .map_err(|_| Error::UnsupportedFeature("too many region points".into()))?;
            let rank_u32 = u32::try_from(rank)
                .map_err(|_| Error::UnsupportedFeature("region rank exceeds u32".into()))?;
            let body_words = 2u32
                .checked_add(count_u32.checked_mul(rank_u32).ok_or_else(|| {
                    Error::InvalidDefinition("region selection size overflow".into())
                })?)
                .ok_or_else(|| Error::InvalidDefinition("region selection size overflow".into()))?;
            let body_bytes = body_words
                .checked_mul(4)
                .ok_or_else(|| Error::InvalidDefinition("region selection size overflow".into()))?;
            out.extend_from_slice(&SEL_TYPE_POINTS.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes()); // version 1
            out.extend_from_slice(&0u32.to_le_bytes()); // padding
            out.extend_from_slice(&body_bytes.to_le_bytes());
            out.extend_from_slice(&rank_u32.to_le_bytes());
            out.extend_from_slice(&count_u32.to_le_bytes());
            for pt in points {
                for &coord in pt {
                    out.extend_from_slice(&to_u32_coord(coord, &target.dataset)?.to_le_bytes());
                }
            }
        }
        RegionSelection::Hyperslab { start, count } => {
            let rank_u32 = u32::try_from(start.len())
                .map_err(|_| Error::UnsupportedFeature("region rank exceeds u32".into()))?;
            let body_words = 2u32
                .checked_add(rank_u32.checked_mul(2).ok_or_else(|| {
                    Error::InvalidDefinition("region selection size overflow".into())
                })?)
                .ok_or_else(|| Error::InvalidDefinition("region selection size overflow".into()))?;
            let body_bytes = body_words
                .checked_mul(4)
                .ok_or_else(|| Error::InvalidDefinition("region selection size overflow".into()))?;
            out.extend_from_slice(&SEL_TYPE_HYPERSLABS.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes()); // version 1
            out.extend_from_slice(&0u32.to_le_bytes()); // padding
            out.extend_from_slice(&body_bytes.to_le_bytes());
            out.extend_from_slice(&rank_u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 block
            for &s in start {
                out.extend_from_slice(&to_u32_coord(s, &target.dataset)?.to_le_bytes());
            }
            for (&s, &c) in start.iter().zip(count) {
                let end = s + (c - 1);
                out.extend_from_slice(&to_u32_coord(end, &target.dataset)?.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Encode dataset element bytes (12 bytes each: `u64` heap collection address +
/// `u32` heap object index) for `H5R_DATASET_REGION`.
pub(crate) fn encode_region_reference_entries(
    heap_objects: &[u32],
    heap: HeapLayout<'_>,
) -> Vec<u8> {
    let mut raw = Vec::with_capacity(heap_objects.len().saturating_mul(12));
    for &obj in heap_objects {
        if obj == 0 {
            raw.extend_from_slice(&[0u8; 12]);
        } else {
            let (collection_addr, index) = heap.locate(obj);
            raw.extend_from_slice(&collection_addr.to_le_bytes());
            raw.extend_from_slice(&index.to_le_bytes());
        }
    }
    raw
}
