//! Filter and convert HDF5 attributes to NetCDF-4 attributes.
//!
//! NetCDF-4 uses several internal HDF5 attributes that should not be exposed
//! to users:
//! - `_NCProperties`: file provenance metadata
//! - `_Netcdf4Dimid`: dimension ID assignment
//! - `_Netcdf4Coordinates`: coordinate variable tracking
//! - `DIMENSION_LIST`: dimension-to-variable references
//! - `REFERENCE_LIST`: variable-to-dimension back-references
//! - `CLASS`: dimension scale marker
//! - `NAME`: dimension scale name

use hdf5_reader::group::Group;
use hdf5_reader::messages::datatype::{Datatype, VarLenKind};

use super::types::hdf5_to_nc_type;
use crate::error::{Error, Result};
use crate::types::{
    NcAttrMeta, NcAttrValue, NcAttribute, NcStringCharset, NcStringPadding, NcType,
};
use crate::user_defined::{read_attribute_values, ValueSource};

/// Internal attribute names that should be hidden from the NetCDF user API.
const INTERNAL_ATTRIBUTES: &[&str] = &[
    "_NCProperties",
    "_Netcdf4Dimid",
    "_Netcdf4Coordinates",
    "_nc3_strict",
    "DIMENSION_LIST",
    "REFERENCE_LIST",
    "CLASS",
    "NAME",
];

/// Returns true if the given attribute name is an internal NetCDF-4/HDF5 attribute
/// that should not be exposed to users.
pub fn is_internal_attribute(name: &str) -> bool {
    INTERNAL_ATTRIBUTES.contains(&name)
}

fn map_h5_encoding(encoding: hdf5_reader::StringEncoding) -> NcStringCharset {
    match encoding {
        hdf5_reader::StringEncoding::Ascii => NcStringCharset::Ascii,
        hdf5_reader::StringEncoding::Utf8 => NcStringCharset::Utf8,
    }
}

fn map_h5_padding(padding: hdf5_reader::StringPadding) -> NcStringPadding {
    match padding {
        hdf5_reader::StringPadding::NullTerminate => NcStringPadding::NullTerminate,
        hdf5_reader::StringPadding::NullPad => NcStringPadding::NullPad,
        hdf5_reader::StringPadding::SpacePad => NcStringPadding::SpacePad,
    }
}

type AttrsWithMeta = (Vec<NcAttribute>, Vec<(String, NcAttrMeta)>);

/// Extract user-visible attributes and their encoding metadata from an HDF5 group.
pub fn extract_group_attributes_with_meta(
    group: &Group,
    metadata_mode: crate::NcMetadataMode,
) -> Result<AttrsWithMeta> {
    collect_visible_attributes_with_meta(
        &group.attributes()?,
        metadata_mode,
        ValueSource::Group(group),
    )
}

/// Extract user-visible attributes and their encoding metadata from an HDF5 dataset.
pub fn extract_variable_attributes_with_meta(
    dataset: &hdf5_reader::Dataset,
    metadata_mode: crate::NcMetadataMode,
) -> Result<AttrsWithMeta> {
    collect_visible_attributes_with_meta(
        &dataset.attributes(),
        metadata_mode,
        ValueSource::Dataset(dataset),
    )
}

/// Extract user-visible attributes from an HDF5 group, filtering out
/// internal NetCDF-4 attributes.
pub fn extract_group_attributes(
    group: &Group,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Vec<NcAttribute>> {
    collect_visible_attributes(
        &group.attributes()?,
        metadata_mode,
        ValueSource::Group(group),
    )
}

/// Extract user-visible attributes from an HDF5 dataset, filtering out
/// internal attributes.
pub fn extract_variable_attributes(
    dataset: &hdf5_reader::Dataset,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Vec<NcAttribute>> {
    collect_visible_attributes(
        &dataset.attributes(),
        metadata_mode,
        ValueSource::Dataset(dataset),
    )
}

fn collect_visible_attributes(
    attrs: &[hdf5_reader::Attribute],
    metadata_mode: crate::NcMetadataMode,
    source: ValueSource<'_>,
) -> Result<Vec<NcAttribute>> {
    Ok(collect_visible_attributes_with_meta(attrs, metadata_mode, source)?.0)
}

fn collect_visible_attributes_with_meta(
    attrs: &[hdf5_reader::Attribute],
    metadata_mode: crate::NcMetadataMode,
    source: ValueSource<'_>,
) -> Result<AttrsWithMeta> {
    let mut nc_attrs = Vec::new();
    let mut metas = Vec::new();
    for attr in attrs {
        if is_internal_attribute(&attr.name) {
            continue;
        }
        if let Some((nc_attr, meta)) = convert_attribute_with_meta(attr, metadata_mode, source)? {
            if meta != NcAttrMeta::default() {
                metas.push((nc_attr.name.clone(), meta));
            }
            nc_attrs.push(nc_attr);
        }
    }
    Ok((nc_attrs, metas))
}

pub fn convert_visible_attribute(
    attr: &hdf5_reader::Attribute,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Option<NcAttribute>> {
    if is_internal_attribute(&attr.name) {
        return Ok(None);
    }
    Ok(convert_attribute_with_meta(attr, metadata_mode, ValueSource::None)?.map(|(a, _)| a))
}

/// Convert an HDF5 attribute to a NetCDF attribute alongside its on-disk encoding metadata.
fn convert_attribute_with_meta(
    attr: &hdf5_reader::Attribute,
    metadata_mode: crate::NcMetadataMode,
    source: ValueSource<'_>,
) -> Result<Option<(NcAttribute, NcAttrMeta)>> {
    let Some((value, meta)) = convert_attribute_value_with_meta(attr, metadata_mode, source)?
    else {
        return Ok(None);
    };

    Ok(Some((
        NcAttribute {
            name: attr.name.clone(),
            value,
        },
        meta,
    )))
}

/// Convert an HDF5 attribute's value to an NcAttrValue.
///
/// Enum attributes become their integer values; other user-defined types
/// retain their type and decoded values. Strict mode rejects invalid payloads.
#[cfg(test)]
fn convert_attribute_value(
    attr: &hdf5_reader::Attribute,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Option<NcAttrValue>> {
    Ok(convert_attribute_value_with_meta(attr, metadata_mode, ValueSource::None)?.map(|(v, _)| v))
}

#[cfg(test)]
fn convert_attribute_value_with_source(
    attr: &hdf5_reader::Attribute,
    metadata_mode: crate::NcMetadataMode,
    source: ValueSource<'_>,
) -> Result<Option<NcAttrValue>> {
    Ok(convert_attribute_value_with_meta(attr, metadata_mode, source)?.map(|(v, _)| v))
}

fn convert_attribute_value_with_meta(
    attr: &hdf5_reader::Attribute,
    metadata_mode: crate::NcMetadataMode,
    source: ValueSource<'_>,
) -> Result<Option<(NcAttrValue, NcAttrMeta)>> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;

    let unsupported = || {
        Error::InvalidData(format!(
            "attribute '{}' uses unsupported NetCDF-4 datatype {:?}",
            attr.name, attr.datatype
        ))
    };

    let read_attr = |result: hdf5_reader::error::Result<NcAttrValue>| match result {
        Ok(value) => Ok(Some((value, NcAttrMeta::default()))),
        Err(err) if err.is_resource_limit() => Err(err.into()),
        Err(err) if strict => Err(Error::InvalidData(format!(
            "attribute '{}' could not be decoded: {err}",
            attr.name
        ))),
        Err(_) => Ok(None),
    };

    match &attr.datatype {
        Datatype::FixedPoint { size, signed, .. } => match (size, signed) {
            (1, true) => read_attr(attr.read_1d::<i8>().map(NcAttrValue::Bytes)),
            (1, false) => read_attr(attr.read_1d::<u8>().map(NcAttrValue::UBytes)),
            (2, true) => read_attr(attr.read_1d::<i16>().map(NcAttrValue::Shorts)),
            (2, false) => read_attr(attr.read_1d::<u16>().map(NcAttrValue::UShorts)),
            (4, true) => read_attr(attr.read_1d::<i32>().map(NcAttrValue::Ints)),
            (4, false) => read_attr(attr.read_1d::<u32>().map(NcAttrValue::UInts)),
            (8, true) => read_attr(attr.read_1d::<i64>().map(NcAttrValue::Int64s)),
            (8, false) => read_attr(attr.read_1d::<u64>().map(NcAttrValue::UInt64s)),
            _ if strict => Err(unsupported()),
            _ => Ok(None),
        },
        Datatype::FloatingPoint { size: 2 | 4, .. } | Datatype::BFloat16 { .. } => {
            read_attr(attr.read_1d::<f32>().map(NcAttrValue::Floats))
        }
        Datatype::FloatingPoint { size: 8, .. } => {
            read_attr(attr.read_1d::<f64>().map(NcAttrValue::Doubles))
        }
        Datatype::FloatingPoint { .. } => {
            if strict {
                Err(unsupported())
            } else {
                Ok(None)
            }
        }
        Datatype::String {
            size,
            padding,
            encoding,
        } => {
            let is_vlen = matches!(size, hdf5_reader::StringSize::Variable);
            let is_scalar = attr.shape.is_empty();
            let decoded =
                read_string_attribute_lossless(attr, source, size, *padding, *encoding, strict);
            let raw_bytes = if !is_vlen
                && (attr.raw_data.contains(&0) || std::str::from_utf8(&attr.raw_data).is_err())
            {
                Some(attr.raw_data.clone())
            } else {
                None
            };
            let meta = NcAttrMeta {
                raw_type: Some(if is_vlen {
                    NcType::String
                } else {
                    NcType::Char
                }),
                is_scalar: Some(is_scalar),
                charset: Some(map_h5_encoding(*encoding)),
                padding: Some(map_h5_padding(*padding)),
                raw_bytes,
            };
            match decoded {
                // Variable-length strings are always `NC_STRING` (`NcAttrValue::Strings`),
                // even when scalar (`shape == []`), keeping them distinct from `NC_CHAR`.
                Ok(values) if is_vlen => Ok(Some((NcAttrValue::Strings(values), meta))),
                Ok(values) if is_scalar => Ok(Some((
                    NcAttrValue::Chars(values.into_iter().next().unwrap_or_default()),
                    meta,
                ))),
                Ok(values) => Ok(Some((NcAttrValue::Strings(values), meta))),
                Err(err) if err.is_resource_limit() => Err(err),
                Err(err) if strict => Err(Error::InvalidData(format!(
                    "attribute '{}' could not be decoded: {err}",
                    attr.name
                ))),
                Err(_) => Ok(None),
            }
        }
        Datatype::VarLen {
            base,
            kind: VarLenKind::String,
            padding,
            encoding,
        } if base.is_vlen_string_base() => {
            let is_scalar = attr.shape.is_empty();
            let decoded = read_vlen_string_attribute_lossless(
                attr, source, *padding, *encoding, true, strict,
            );
            let meta = NcAttrMeta {
                raw_type: Some(NcType::String),
                is_scalar: Some(is_scalar),
                charset: Some(map_h5_encoding(*encoding)),
                padding: Some(map_h5_padding(*padding)),
                raw_bytes: None,
            };
            match decoded {
                Ok(values) => Ok(Some((NcAttrValue::Strings(values), meta))),
                Err(err) if err.is_resource_limit() => Err(err),
                Err(err) if strict => Err(Error::InvalidData(format!(
                    "attribute '{}' could not be decoded: {err}",
                    attr.name
                ))),
                Err(_) => Ok(None),
            }
        }
        Datatype::Enum { base, .. } => {
            let integers = hdf5_reader::Attribute {
                datatype: (**base).clone(),
                ..attr.clone()
            };
            convert_attribute_value_with_meta(&integers, metadata_mode, source)
        }
        datatype if hdf5_to_nc_type(datatype).is_ok() => {
            let dtype = hdf5_to_nc_type(datatype)?;
            read_attribute_values(source, attr)
                .map(|values| {
                    Some((
                        NcAttrValue::UserDefined { dtype, values },
                        NcAttrMeta::default(),
                    ))
                })
                .or_else(|err| {
                    if strict || err.is_resource_limit() {
                        Err(err)
                    } else {
                        Ok(None)
                    }
                })
        }
        _ if strict => Err(unsupported()),
        _ => Ok(None),
    }
}

fn attr_element_count(attr: &hdf5_reader::Attribute) -> Result<usize> {
    if attr.shape.is_empty() {
        return Ok(1);
    }
    let count =
        crate::types::checked_shape_elements(&attr.shape, "string attribute element count")?;
    crate::types::checked_usize_from_u64(count, "string attribute element count")
}

fn read_string_attribute_lossless(
    attr: &hdf5_reader::Attribute,
    source: ValueSource<'_>,
    size: &hdf5_reader::StringSize,
    padding: hdf5_reader::StringPadding,
    encoding: hdf5_reader::StringEncoding,
    strict: bool,
) -> Result<Vec<String>> {
    match size {
        hdf5_reader::StringSize::Fixed(len) => {
            let elem_len = usize::try_from(*len).map_err(|_| {
                Error::InvalidData("fixed string attribute length exceeds usize".into())
            })?;
            let count = attr_element_count(attr)?;
            let needed = count.checked_mul(elem_len).ok_or_else(|| {
                Error::InvalidData("fixed string attribute byte size exceeds usize".into())
            })?;
            if attr.raw_data.len() < needed {
                return Err(Error::InvalidData(format!(
                    "fixed string attribute '{}' data too short: need {needed}, have {}",
                    attr.name,
                    attr.raw_data.len()
                )));
            }
            if elem_len == 0 {
                return Ok(vec![String::new(); count]);
            }
            Ok(attr.raw_data[..needed]
                .chunks_exact(elem_len)
                .map(|raw| crate::text::decode_hdf5_string_bytes(raw, padding, encoding, None))
                .collect())
        }
        hdf5_reader::StringSize::Variable => {
            read_vlen_string_attribute_lossless(attr, source, padding, encoding, false, strict)
        }
    }
}

/// Decode a scalar string attribute on a dataset using the shared lossless
/// text decoder (`crate::text`) so non-UTF-8 metadata bytes never fail or get
/// replaced with `U+FFFD`.
pub(crate) fn read_dataset_attr_string_lossless(
    dataset: &hdf5_reader::Dataset,
    attr: &hdf5_reader::Attribute,
) -> Result<String> {
    let source = ValueSource::Dataset(dataset);
    let values = match &attr.datatype {
        Datatype::String {
            size,
            padding,
            encoding,
        } => read_string_attribute_lossless(attr, source, size, *padding, *encoding, true)?,
        Datatype::VarLen {
            base,
            kind: VarLenKind::String,
            padding,
            encoding,
        } if base.is_vlen_string_base() => {
            read_vlen_string_attribute_lossless(attr, source, *padding, *encoding, true, true)?
        }
        other => {
            return Err(Error::InvalidData(format!(
                "attribute '{}' expected string datatype, got {other:?}",
                attr.name
            )));
        }
    };
    match values.len() {
        1 => Ok(values.into_iter().next().unwrap_or_default()),
        count => Err(Error::InvalidData(format!(
            "attribute '{}' expected 1 string element, got {count}",
            attr.name
        ))),
    }
}

fn read_vlen_string_attribute_lossless(
    attr: &hdf5_reader::Attribute,
    source: ValueSource<'_>,
    padding: hdf5_reader::StringPadding,
    encoding: hdf5_reader::StringEncoding,
    is_byte_vlen: bool,
    strict: bool,
) -> Result<Vec<String>> {
    // For `Datatype::String { Variable }`, `raw_data` always holds raw heap
    // references, so bypass `attr.decoded_strings` whenever a `source` is
    // available and decode directly through `crate::text`.
    if !is_byte_vlen && !matches!(source, ValueSource::None) {
        return resolve_vlen_strings_from_source(attr, source, padding, encoding);
    }
    if let Some(decoded) = &attr.decoded_strings {
        return Ok(decoded.clone());
    }
    if matches!(source, ValueSource::None) {
        return if attr.shape.is_empty() {
            Ok(vec![attr.read_string()?])
        } else {
            Ok(attr.read_strings()?)
        };
    }
    let count = attr_element_count(attr)?;
    if is_byte_vlen && count == 1 {
        let ref_size = source.vlen_reference_size()?;
        // For scalar byte-vlen string attributes, `hdf5-reader` replaces `raw_data`
        // with resolved bytes when heap lookup succeeded. If its length differs from
        // a vlen reference slot (or resolving fails in non-strict mode), decode directly.
        if attr.raw_data.len() == ref_size {
            match source.resolve_vlen_reference_bytes(&attr.raw_data, 1) {
                Ok(raw) => {
                    return Ok(vec![crate::text::decode_hdf5_string_bytes(
                        &raw, padding, encoding, None,
                    )]);
                }
                Err(err) if strict || err.is_resource_limit() => return Err(err),
                Err(_) => {}
            }
        }
        return Ok(vec![crate::text::decode_hdf5_string_bytes(
            &attr.raw_data,
            padding,
            encoding,
            None,
        )]);
    }
    resolve_vlen_strings_from_source(attr, source, padding, encoding)
}

fn resolve_vlen_strings_from_source(
    attr: &hdf5_reader::Attribute,
    source: ValueSource<'_>,
    padding: hdf5_reader::StringPadding,
    encoding: hdf5_reader::StringEncoding,
) -> Result<Vec<String>> {
    let ref_size = source.vlen_reference_size()?;
    let count = attr_element_count(attr)?;
    let needed = count.checked_mul(ref_size).ok_or_else(|| {
        Error::InvalidData("variable-length string attribute size exceeds usize".into())
    })?;
    if attr.raw_data.len() < needed {
        return Err(Error::InvalidData(format!(
            "variable-length string attribute '{}' data too short: need {needed}, have {}",
            attr.name,
            attr.raw_data.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for entry in attr.raw_data[..needed].chunks_exact(ref_size) {
        let raw = source.resolve_vlen_reference_bytes(entry, 1)?;
        out.push(crate::text::decode_hdf5_string_bytes(
            &raw, padding, encoding, None,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use hdf5_reader::Attribute;
    use hdf5_reader::ByteOrder;

    use super::*;

    #[test]
    fn strict_mode_rejects_attribute_types_netcdf4_does_not_have() {
        let attr = Attribute {
            name: "fp128_attr".to_string(),
            datatype: Datatype::FloatingPoint {
                size: 16,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![1],
            raw_data: vec![0; 16],
            decoded_strings: None,
        };

        let err = convert_attribute_value(&attr, crate::NcMetadataMode::Strict).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn user_defined_attribute_types_are_preserved_in_both_modes() {
        let attr = Attribute {
            name: "opaque_attr".to_string(),
            datatype: Datatype::Opaque {
                size: 4,
                tag: "test".to_string(),
            },
            shape: vec![1],
            raw_data: vec![0, 0, 0, 0],
            decoded_strings: None,
        };

        for mode in [crate::NcMetadataMode::Strict, crate::NcMetadataMode::Lossy] {
            assert!(matches!(convert_attribute_value(&attr, mode).unwrap(),
                Some(NcAttrValue::UserDefined { values, .. })
                    if values == vec![crate::NcValue::Opaque(vec![0; 4])]
            ));
        }
    }

    #[test]
    fn enum_attributes_read_as_their_integers() {
        let attr = Attribute {
            name: "_FillValue".to_string(),
            datatype: Datatype::Enum {
                base: Box::new(Datatype::FixedPoint {
                    size: 2,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                }),
                members: Vec::new(),
            },
            shape: vec![2],
            raw_data: vec![1, 0, 0xff, 0xff],
            decoded_strings: None,
        };

        assert_eq!(
            convert_attribute_value(&attr, crate::NcMetadataMode::Strict).unwrap(),
            Some(NcAttrValue::Shorts(vec![1, -1]))
        );
    }

    #[test]
    fn dangling_vlen_attribute_references_error_in_strict_mode() {
        let file = hdf5_reader::Hdf5File::from_bytes(include_bytes!(
            "../../../../testdata/netcdf4/nc4_user_attribute_values.nc"
        ))
        .unwrap();
        let group = file.root_group().unwrap();
        let mut attr = group.attribute("sequences").unwrap();
        let index = 4 + usize::from(group.offset_size());
        attr.raw_data[index..index + 4].copy_from_slice(&65535u32.to_le_bytes());
        assert!(convert_attribute_value_with_source(
            &attr,
            crate::NcMetadataMode::Strict,
            ValueSource::Group(&group)
        )
        .is_err());
        assert!(convert_attribute_value_with_source(
            &attr,
            crate::NcMetadataMode::Lossy,
            ValueSource::Group(&group)
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn lossy_mode_skips_unsupported_attribute_types() {
        let attr = Attribute {
            name: "bad_int".to_string(),
            datatype: Datatype::FixedPoint {
                size: 16,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![1],
            raw_data: vec![0; 16],
            decoded_strings: None,
        };

        assert!(convert_attribute_value(&attr, crate::NcMetadataMode::Lossy)
            .unwrap()
            .is_none());
    }

    #[test]
    fn fixed_latin1_string_attribute_decodes_losslessly_in_strict_mode() {
        let attr = Attribute {
            name: "institution".to_string(),
            datatype: Datatype::String {
                size: hdf5_reader::StringSize::Fixed(14),
                padding: hdf5_reader::StringPadding::NullPad,
                encoding: hdf5_reader::StringEncoding::Ascii,
            },
            shape: vec![],
            raw_data: b"Universit\xe4t\0\0\0".to_vec(),
            decoded_strings: None,
        };

        let decoded = convert_attribute_value(&attr, crate::NcMetadataMode::Strict)
            .unwrap()
            .unwrap();
        assert_eq!(decoded, NcAttrValue::Chars("Universität".to_string()));
    }

    #[test]
    fn float16_attribute_converts_to_floats() {
        let attr = Attribute {
            name: "half".to_string(),
            datatype: Datatype::FloatingPoint {
                size: 2,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![2],
            raw_data: [0x3C00u16, 0x4000u16]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            decoded_strings: None,
        };
        let decoded = convert_attribute_value(&attr, crate::NcMetadataMode::Strict)
            .unwrap()
            .unwrap();
        assert_eq!(decoded, NcAttrValue::Floats(vec![1.0, 2.0]));
    }

    #[test]
    fn dangling_scalar_byte_vlen_attribute_errors_in_strict_mode() {
        let file = hdf5_reader::Hdf5File::from_bytes(include_bytes!(
            "../../../../testdata/netcdf4/nc4_user_attribute_values.nc"
        ))
        .unwrap();
        let group = file.root_group().unwrap();
        let ref_size = 4 + usize::from(group.offset_size()) + 4;
        let mut raw_ref = vec![0u8; ref_size];
        raw_ref[..4].copy_from_slice(&4u32.to_le_bytes());
        raw_ref[4 + usize::from(group.offset_size())..].copy_from_slice(&65535u32.to_le_bytes());
        let attr = Attribute {
            name: "dangling_scalar_byte_vlen".to_string(),
            datatype: Datatype::VarLen {
                base: Box::new(Datatype::FixedPoint {
                    size: 1,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                }),
                kind: VarLenKind::String,
                padding: hdf5_reader::StringPadding::NullTerminate,
                encoding: hdf5_reader::StringEncoding::Utf8,
            },
            shape: vec![],
            raw_data: raw_ref,
            decoded_strings: None,
        };
        assert!(convert_attribute_value_with_source(
            &attr,
            crate::NcMetadataMode::Strict,
            ValueSource::Group(&group),
        )
        .is_err());
    }

    #[test]
    fn bfloat16_attribute_converts_to_floats() {
        let attr = Attribute {
            name: "_FillValue".to_string(),
            datatype: Datatype::BFloat16 {
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![2],
            raw_data: [0x3FC0u16, 0xC010u16] // 1.5, -2.25
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            decoded_strings: None,
        };
        let decoded = convert_attribute_value(&attr, crate::NcMetadataMode::Strict)
            .unwrap()
            .unwrap();
        assert_eq!(decoded, NcAttrValue::Floats(vec![1.5, -2.25]));
    }
}
