//! Decoders for NetCDF-4 user-defined data values.

use hdf5_reader::{ByteOrder, Dataset, Datatype, H5Type, SliceInfo, StringSize, VarLenKind};
use ndarray::{ArrayD, IxDyn};

use crate::error::{Error, Result};
use crate::types::{NcIntegerValue, NcType};

pub use netcdf_core::{NcArrayValue, NcCompoundValueField, NcEnumValue, NcValue};

#[derive(Clone, Copy)]
pub(crate) enum ValueSource<'a> {
    Dataset(&'a Dataset),
    Group(&'a hdf5_reader::group::Group),
    None,
}

impl ValueSource<'_> {
    pub(crate) fn vlen_reference_size(self) -> Result<usize> {
        match self {
            Self::Dataset(dataset) => Ok(dataset.vlen_reference_size()),
            Self::Group(group) => Ok(8 + usize::from(group.offset_size())),
            Self::None => Err(Error::InvalidData(
                "variable-length value requires file context".into(),
            )),
        }
    }

    pub(crate) fn resolve_vlen_reference_bytes(self, bytes: &[u8], size: usize) -> Result<Vec<u8>> {
        match self {
            Self::Dataset(dataset) => Ok(dataset.resolve_vlen_reference_bytes(bytes, size)?),
            Self::Group(group) => Ok(group.resolve_vlen_reference_bytes(bytes, size)?),
            Self::None => Err(Error::InvalidData(
                "variable-length value requires file context".into(),
            )),
        }
    }
}

/// A borrowed view of one logical NetCDF-4 value.
///
/// `NcValueView` lets callers decode directly into domain types without first
/// allocating a full [`NcValue`] tree. Use [`NcValueView::to_owned_value`] for
/// the dynamic representation.
#[derive(Clone, Copy)]
pub struct NcValueView<'a> {
    source: ValueSource<'a>,
    dtype: &'a Datatype,
    bytes: &'a [u8],
}

impl<'a> NcValueView<'a> {
    fn from_source(source: ValueSource<'a>, dtype: &'a Datatype, bytes: &'a [u8]) -> Self {
        Self {
            source,
            dtype,
            bytes,
        }
    }
    pub(crate) fn new(dataset: &'a Dataset, dtype: &'a Datatype, bytes: &'a [u8]) -> Self {
        Self {
            source: ValueSource::Dataset(dataset),
            dtype,
            bytes,
        }
    }

    /// The NetCDF type represented by this value.
    pub fn nc_type(&self) -> Result<NcType> {
        crate::nc4::types::hdf5_to_nc_type(self.dtype)
    }

    /// Decode this value into the dynamic owned representation.
    pub fn to_owned_value(&self) -> Result<NcValue> {
        decode_value(self.source, self.dtype, self.bytes)
    }

    /// Decode this value as a NetCDF integer or enum base integer.
    pub fn integer(&self) -> Result<NcIntegerValue> {
        match self.dtype {
            Datatype::FixedPoint {
                size,
                signed,
                byte_order,
            } => crate::nc4::types::decode_fixed_point_integer(
                self.bytes,
                *size,
                *signed,
                *byte_order,
            ),
            Datatype::Enum { base, .. } => crate::nc4::types::decode_enum_integer(base, self.bytes),
            other => Err(Error::TypeMismatch {
                expected: "integer or enum value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Decode this value as `f32` (widening IEEE `binary16` and `bfloat16` bit-exactly).
    pub fn f32(&self) -> Result<f32> {
        match self.dtype {
            Datatype::FloatingPoint {
                size: 4,
                byte_order,
            } => Ok(f32::from_ne_bytes(read_ordered_bytes::<4>(
                self.bytes,
                *byte_order,
            )?)),
            Datatype::FloatingPoint {
                size: 2,
                byte_order,
            } => Ok(hdf5_reader::float16::f16_bits_to_f32(u16::from_ne_bytes(
                read_ordered_bytes::<2>(self.bytes, *byte_order)?,
            ))),
            Datatype::BFloat16 { byte_order } => Ok(hdf5_reader::float16::bf16_bits_to_f32(
                u16::from_ne_bytes(read_ordered_bytes::<2>(self.bytes, *byte_order)?),
            )),
            other => Err(Error::TypeMismatch {
                expected: "f32".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Decode this value as `f64`.
    pub fn f64(&self) -> Result<f64> {
        match self.dtype {
            Datatype::FloatingPoint {
                size: 8,
                byte_order,
            } => Ok(f64::from_ne_bytes(read_ordered_bytes::<8>(
                self.bytes,
                *byte_order,
            )?)),
            other => Err(Error::TypeMismatch {
                expected: "f64".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Decode this value as a NetCDF-4 enum.
    pub fn enum_value(&self) -> Result<NcEnumValue> {
        match self.dtype {
            Datatype::Enum { base, members } => {
                let value = crate::nc4::types::decode_enum_integer(base, self.bytes)?;
                let mut member_name = None;
                for member in members {
                    if crate::nc4::types::decode_enum_integer(base, &member.value)? == value {
                        member_name = Some(member.name.clone());
                        break;
                    }
                }
                Ok(NcEnumValue {
                    value,
                    member: member_name,
                })
            }
            other => Err(Error::TypeMismatch {
                expected: "enum value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Borrow this value as an opaque byte blob.
    pub fn opaque_bytes(&self) -> Result<&'a [u8]> {
        match self.dtype {
            Datatype::Opaque { size, .. } => {
                let size = checked_usize(*size as u64, "opaque byte size")?;
                require_len(self.bytes, size, "opaque value")?;
                Ok(&self.bytes[..size])
            }
            other => Err(Error::TypeMismatch {
                expected: "opaque value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Borrow a field from a compound value by name.
    pub fn compound_field(&self, name: &str) -> Result<NcValueView<'a>> {
        match self.dtype {
            Datatype::Compound { fields, .. } => {
                let field = fields
                    .iter()
                    .find(|field| field.name == name)
                    .ok_or_else(|| {
                        Error::InvalidData(format!("compound field not found: {name}"))
                    })?;
                let start = checked_usize(field.byte_offset as u64, "compound field offset")?;
                let len = value_size(self.source, &field.datatype)?;
                let end = checked_add_usize(start, len, "compound field end")?;
                require_len(self.bytes, end, "compound value")?;
                Ok(NcValueView::from_source(
                    self.source,
                    &field.datatype,
                    &self.bytes[start..end],
                ))
            }
            other => Err(Error::TypeMismatch {
                expected: "compound value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Borrow all fields from a compound value in declaration order.
    pub fn compound_fields(&self) -> Result<Vec<NcCompoundFieldView<'a>>> {
        match self.dtype {
            Datatype::Compound { fields, .. } => fields
                .iter()
                .map(|field| {
                    let start = checked_usize(field.byte_offset as u64, "compound field offset")?;
                    let len = value_size(self.source, &field.datatype)?;
                    let end = checked_add_usize(start, len, "compound field end")?;
                    require_len(self.bytes, end, "compound value")?;
                    Ok(NcCompoundFieldView {
                        name: &field.name,
                        value: NcValueView::from_source(
                            self.source,
                            &field.datatype,
                            &self.bytes[start..end],
                        ),
                    })
                })
                .collect(),
            other => Err(Error::TypeMismatch {
                expected: "compound value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Borrow all fixed-size array elements in row-major order.
    pub fn array_elements(&self) -> Result<Vec<NcValueView<'a>>> {
        match self.dtype {
            Datatype::Array { base, dims } => {
                let count = checked_product_u64(dims, "array element count")?;
                let elem_size = value_size(self.source, base)?;
                let total = checked_mul_usize(count, elem_size, "array byte size")?;
                require_len(self.bytes, total, "array value")?;
                let mut values = Vec::with_capacity(count);
                for index in 0..count {
                    let start = checked_mul_usize(index, elem_size, "array element offset")?;
                    let end = checked_add_usize(start, elem_size, "array element end")?;
                    values.push(NcValueView::from_source(
                        self.source,
                        base,
                        &self.bytes[start..end],
                    ));
                }
                Ok(values)
            }
            other => Err(Error::TypeMismatch {
                expected: "array value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Decode a non-string vlen value into owned values.
    pub fn vlen_values(&self) -> Result<Vec<NcValue>> {
        match self.dtype {
            Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            } => Err(Error::TypeMismatch {
                expected: "non-string vlen value".to_string(),
                actual: format!("{:?}", self.dtype),
            }),
            Datatype::VarLen { base, .. } => decode_vlen_values(self.source, base, self.bytes),
            other => Err(Error::TypeMismatch {
                expected: "vlen value".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }
}

/// A borrowed compound field view.
#[derive(Clone, Copy)]
pub struct NcCompoundFieldView<'a> {
    pub name: &'a str,
    pub value: NcValueView<'a>,
}

pub(crate) fn read_dataset_with_decoder<T, F>(
    dataset: &Dataset,
    mut decoder: F,
) -> Result<ArrayD<T>>
where
    F: FnMut(NcValueView<'_>) -> Result<T>,
{
    let raw = dataset.read_raw_bytes()?;
    let count = checked_usize(dataset.num_elements()?, "NetCDF-4 variable element count")?;
    let elem_size = value_size(ValueSource::Dataset(dataset), dataset.dtype())?;
    let total = checked_mul_usize(count, elem_size, "NetCDF-4 variable byte size")?;
    require_len(&raw, total, "NetCDF-4 variable data")?;
    dataset.prefetch_vlen_global_heaps(&raw[..total]);

    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let start = checked_mul_usize(index, elem_size, "NetCDF-4 element byte offset")?;
        let end = checked_add_usize(start, elem_size, "NetCDF-4 element byte end")?;
        values.push(decoder(NcValueView::new(
            dataset,
            dataset.dtype(),
            &raw[start..end],
        ))?);
    }

    let shape = dataset
        .shape()
        .iter()
        .map(|&dim| checked_usize(dim, "NetCDF-4 variable dimension"))
        .collect::<Result<Vec<_>>>()?;
    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|err| Error::InvalidData(format!("array shape error: {err}")))
}

/// Single raw 1-byte element used for chunk-scoped `NC_CHAR` hyperslab reads.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawCharByte(pub(crate) u8);

/// Convert a contiguous `ArrayD<RawCharByte>` to `ArrayD<u8>` without copying.
pub(crate) fn raw_char_array_to_u8(raw: ArrayD<RawCharByte>) -> ArrayD<u8> {
    if raw.is_standard_layout() {
        let shape = raw.shape().to_vec();
        let (mut vec, offset) = raw.into_raw_vec_and_offset();
        if offset == Some(0) && vec.len() == shape.iter().product::<usize>() {
            let ptr = vec.as_mut_ptr().cast::<u8>();
            let len = vec.len();
            let cap = vec.capacity();
            std::mem::forget(vec);
            // SAFETY: `RawCharByte` is `#[repr(transparent)]` over `u8`, so
            // layout, alignment, and validity match identically.
            let bytes = unsafe { Vec::from_raw_parts(ptr, len, cap) };
            if let Ok(arr) = ArrayD::from_shape_vec(IxDyn(&shape), bytes) {
                return arr;
            }
        }
        return ArrayD::from_shape_vec(IxDyn(&shape), Vec::new())
            .unwrap_or_else(|_| ArrayD::zeros(IxDyn(&shape)));
    }
    raw.mapv(|b| b.0)
}

impl H5Type for RawCharByte {
    fn hdf5_type() -> Datatype {
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        }
    }

    fn from_bytes(bytes: &[u8], _dtype: &Datatype) -> hdf5_reader::error::Result<Self> {
        let Some(&byte) = bytes.first() else {
            return Err(hdf5_reader::error::Error::InvalidData(
                "expected 1 byte for char element, got 0".to_string(),
            ));
        };
        Ok(Self(byte))
    }

    fn element_size(_dtype: &Datatype) -> usize {
        1
    }

    fn decode_vec(
        raw: &[u8],
        _dtype: &Datatype,
        count: usize,
    ) -> Option<hdf5_reader::error::Result<Vec<Self>>> {
        if raw.len() != count {
            return Some(Err(hdf5_reader::error::Error::InvalidData(format!(
                "char slice buffer has {} bytes, expected {count}",
                raw.len()
            ))));
        }
        Some(Ok(raw.iter().copied().map(Self).collect()))
    }
}

/// Raw element byte slice used for chunk-scoped `NC_STRING` and user-defined hyperslab reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawElement(pub(crate) Vec<u8>);

impl H5Type for RawElement {
    fn hdf5_type() -> Datatype {
        Datatype::Opaque {
            size: 0,
            tag: "raw".to_string(),
        }
    }

    fn from_bytes(bytes: &[u8], _dtype: &Datatype) -> hdf5_reader::error::Result<Self> {
        Ok(Self(bytes.to_vec()))
    }

    fn element_size(dtype: &Datatype) -> usize {
        hdf5_reader::datatype_api::dtype_element_size(dtype).unwrap_or(0)
    }

    fn decode_vec(
        raw: &[u8],
        _dtype: &Datatype,
        count: usize,
    ) -> Option<hdf5_reader::error::Result<Vec<Self>>> {
        if count == 0 {
            return Some(Ok(Vec::new()));
        }
        if raw.is_empty() {
            return Some(Ok(vec![Self(Vec::new()); count]));
        }
        if raw.len() % count != 0 {
            return None;
        }
        let elem_len = raw.len() / count;
        Some(Ok(raw
            .chunks_exact(elem_len)
            .map(|chunk| Self(chunk.to_vec()))
            .collect()))
    }
}

pub(crate) fn read_dataset_values(dataset: &Dataset) -> Result<ArrayD<NcValue>> {
    read_dataset_with_decoder(dataset, |value| value.to_owned_value())
}

pub(crate) fn read_dataset_slice_with_decoder<T, F>(
    dataset: &Dataset,
    selection: &SliceInfo,
    mut decoder: F,
) -> Result<ArrayD<T>>
where
    F: FnMut(NcValueView<'_>) -> Result<T>,
{
    let raw_elements = dataset.read_slice::<RawElement>(selection)?;
    dataset
        .prefetch_vlen_global_heaps_for_elements(raw_elements.iter().map(|elem| elem.0.as_slice()));
    let shape = raw_elements.shape().to_vec();
    let mut values = Vec::with_capacity(raw_elements.len());
    for elem in &raw_elements {
        values.push(decoder(NcValueView::new(
            dataset,
            dataset.dtype(),
            &elem.0,
        ))?);
    }
    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|err| Error::InvalidData(format!("array shape error: {err}")))
}

pub(crate) fn read_dataset_slice_values(
    dataset: &Dataset,
    selection: &SliceInfo,
) -> Result<ArrayD<NcValue>> {
    read_dataset_slice_with_decoder(dataset, selection, |value| value.to_owned_value())
}

pub(crate) fn read_attribute_values(
    source: ValueSource<'_>,
    attribute: &hdf5_reader::Attribute,
) -> Result<Vec<NcValue>> {
    let count = checked_usize(attribute.num_elements()?, "attribute element count")?;
    let size = value_size(source, &attribute.datatype)?;
    let total = checked_mul_usize(count, size, "attribute byte size")?;
    require_len(&attribute.raw_data, total, "attribute value")?;
    if size == 0 {
        return Err(Error::InvalidData(
            "attribute element has zero byte size".into(),
        ));
    }
    attribute.raw_data[..total]
        .chunks_exact(size)
        .map(|bytes| decode_value(source, &attribute.datatype, bytes))
        .collect()
}

fn decode_value(source: ValueSource<'_>, dtype: &Datatype, bytes: &[u8]) -> Result<NcValue> {
    match dtype {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => integer_to_value(crate::nc4::types::decode_fixed_point_integer(
            bytes,
            *size,
            *signed,
            *byte_order,
        )?),
        Datatype::FloatingPoint {
            size: 2,
            byte_order,
        } => Ok(NcValue::Float(hdf5_reader::float16::f16_bits_to_f32(
            u16::from_ne_bytes(read_ordered_bytes::<2>(bytes, *byte_order)?),
        ))),
        Datatype::BFloat16 { byte_order } => {
            Ok(NcValue::Float(hdf5_reader::float16::bf16_bits_to_f32(
                u16::from_ne_bytes(read_ordered_bytes::<2>(bytes, *byte_order)?),
            )))
        }
        Datatype::Complex {
            component_size: 2,
            byte_order,
        } => {
            let re = hdf5_reader::float16::f16_bits_to_f32(u16::from_ne_bytes(
                read_ordered_bytes::<2>(bytes, *byte_order)?,
            ));
            let im = hdf5_reader::float16::f16_bits_to_f32(u16::from_ne_bytes(
                read_ordered_bytes::<2>(&bytes[2..], *byte_order)?,
            ));
            Ok(NcValue::Compound(vec![
                NcCompoundValueField {
                    name: "r".to_string(),
                    value: NcValue::Float(re),
                },
                NcCompoundValueField {
                    name: "i".to_string(),
                    value: NcValue::Float(im),
                },
            ]))
        }
        Datatype::Complex {
            component_size: 4,
            byte_order,
        } => {
            let re = f32::from_ne_bytes(read_ordered_bytes::<4>(bytes, *byte_order)?);
            let im = f32::from_ne_bytes(read_ordered_bytes::<4>(&bytes[4..], *byte_order)?);
            Ok(NcValue::Compound(vec![
                NcCompoundValueField {
                    name: "r".to_string(),
                    value: NcValue::Float(re),
                },
                NcCompoundValueField {
                    name: "i".to_string(),
                    value: NcValue::Float(im),
                },
            ]))
        }
        Datatype::Complex {
            component_size: 8,
            byte_order,
        } => {
            let re = f64::from_ne_bytes(read_ordered_bytes::<8>(bytes, *byte_order)?);
            let im = f64::from_ne_bytes(read_ordered_bytes::<8>(&bytes[8..], *byte_order)?);
            Ok(NcValue::Compound(vec![
                NcCompoundValueField {
                    name: "r".to_string(),
                    value: NcValue::Double(re),
                },
                NcCompoundValueField {
                    name: "i".to_string(),
                    value: NcValue::Double(im),
                },
            ]))
        }
        Datatype::Bitfield { size, byte_order } if matches!(size, 1 | 2 | 4 | 8) => {
            integer_to_value(crate::nc4::types::decode_fixed_point_integer(
                bytes,
                *size,
                false,
                *byte_order,
            )?)
        }
        Datatype::Bitfield { size, .. } | Datatype::Reference { size, .. } => {
            let len = usize::from(*size);
            require_len(bytes, len, "bitfield/reference value")?;
            Ok(NcValue::Opaque(bytes[..len].to_vec()))
        }
        Datatype::FloatingPoint {
            size: 4,
            byte_order,
        } => Ok(NcValue::Float(f32::from_ne_bytes(read_ordered_bytes::<4>(
            bytes,
            *byte_order,
        )?))),
        Datatype::FloatingPoint {
            size: 8,
            byte_order,
        } => Ok(NcValue::Double(f64::from_ne_bytes(
            read_ordered_bytes::<8>(bytes, *byte_order)?,
        ))),
        Datatype::FloatingPoint { size, .. } => Err(Error::InvalidData(format!(
            "unsupported floating-point size {size}"
        ))),
        Datatype::String {
            size: StringSize::Fixed(len),
            padding,
            encoding,
        } => {
            let len = checked_usize(*len as u64, "fixed string length")?;
            require_len(bytes, len, "fixed string value")?;
            Ok(NcValue::String(crate::text::decode_hdf5_string_bytes(
                &bytes[..len],
                *padding,
                *encoding,
                None,
            )))
        }
        Datatype::String {
            size: StringSize::Variable,
            padding,
            encoding,
        } => {
            let raw = source.resolve_vlen_reference_bytes(bytes, 1)?;
            Ok(NcValue::String(crate::text::decode_hdf5_string_bytes(
                &raw, *padding, *encoding, None,
            )))
        }
        Datatype::Enum { .. } => Ok(NcValue::Enum(
            NcValueView::from_source(source, dtype, bytes).enum_value()?,
        )),
        Datatype::Opaque { size, .. } => {
            let size = checked_usize(*size as u64, "opaque byte size")?;
            require_len(bytes, size, "opaque value")?;
            Ok(NcValue::Opaque(bytes[..size].to_vec()))
        }
        Datatype::Compound { fields, .. } => {
            let mut decoded = Vec::with_capacity(fields.len());
            for field in fields {
                let start = checked_usize(field.byte_offset as u64, "compound field offset")?;
                let len = value_size(source, &field.datatype)?;
                let end = checked_add_usize(start, len, "compound field end")?;
                require_len(bytes, end, "compound value")?;
                decoded.push(NcCompoundValueField {
                    name: field.name.clone(),
                    value: decode_value(source, &field.datatype, &bytes[start..end])?,
                });
            }
            Ok(NcValue::Compound(decoded))
        }
        Datatype::Array { base, dims } => {
            let count = checked_product_u64(dims, "array element count")?;
            let elem_size = value_size(source, base)?;
            let total = checked_mul_usize(count, elem_size, "array byte size")?;
            require_len(bytes, total, "array value")?;
            let mut values = Vec::with_capacity(count);
            for index in 0..count {
                let start = checked_mul_usize(index, elem_size, "array element offset")?;
                let end = checked_add_usize(start, elem_size, "array element end")?;
                values.push(decode_value(source, base, &bytes[start..end])?);
            }
            Ok(NcValue::Array(NcArrayValue {
                dims: dims.clone(),
                values,
            }))
        }
        Datatype::VarLen {
            base,
            kind: VarLenKind::String,
            padding,
            encoding,
        } if base.is_vlen_string_base() => {
            let raw = source.resolve_vlen_reference_bytes(bytes, 1)?;
            Ok(NcValue::String(crate::text::decode_hdf5_string_bytes(
                &raw, *padding, *encoding, None,
            )))
        }
        Datatype::VarLen { base, .. } => {
            Ok(NcValue::VLen(decode_vlen_values(source, base, bytes)?))
        }
        other => Err(Error::InvalidData(format!(
            "unsupported NetCDF-4 user-defined datatype: {other:?}"
        ))),
    }
}

fn decode_vlen_values(
    source: ValueSource<'_>,
    base: &Datatype,
    reference: &[u8],
) -> Result<Vec<NcValue>> {
    let elem_size = value_size(source, base)?;
    let raw = source.resolve_vlen_reference_bytes(reference, elem_size)?;
    if elem_size == 0 {
        return Err(Error::InvalidData(
            "vlen base type has zero byte size".to_string(),
        ));
    }
    if raw.len() % elem_size != 0 {
        return Err(Error::InvalidData(format!(
            "vlen payload has {} bytes, not a multiple of element size {}",
            raw.len(),
            elem_size
        )));
    }

    let count = raw.len() / elem_size;
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let start = checked_mul_usize(index, elem_size, "vlen element offset")?;
        let end = checked_add_usize(start, elem_size, "vlen element end")?;
        values.push(decode_value(source, base, &raw[start..end])?);
    }
    Ok(values)
}

fn integer_to_value(value: NcIntegerValue) -> Result<NcValue> {
    Ok(match value {
        NcIntegerValue::I8(value) => NcValue::Byte(value),
        NcIntegerValue::U8(value) => NcValue::UByte(value),
        NcIntegerValue::I16(value) => NcValue::Short(value),
        NcIntegerValue::U16(value) => NcValue::UShort(value),
        NcIntegerValue::I32(value) => NcValue::Int(value),
        NcIntegerValue::U32(value) => NcValue::UInt(value),
        NcIntegerValue::I64(value) => NcValue::Int64(value),
        NcIntegerValue::U64(value) => NcValue::UInt64(value),
    })
}

fn value_size(source: ValueSource<'_>, dtype: &Datatype) -> Result<usize> {
    match dtype {
        Datatype::String {
            size: StringSize::Variable,
            ..
        }
        | Datatype::VarLen { .. } => source.vlen_reference_size(),
        Datatype::Array { base, dims } => {
            let count = checked_product_u64(dims, "array element count")?;
            let elem_size = value_size(source, base)?;
            checked_mul_usize(count, elem_size, "array byte size")
        }
        Datatype::Enum { base, .. } => value_size(source, base),
        Datatype::FixedPoint { size, .. }
        | Datatype::FloatingPoint { size, .. }
        | Datatype::Bitfield { size, .. }
        | Datatype::Reference { size, .. } => Ok(*size as usize),
        Datatype::BFloat16 { .. } => Ok(2),
        Datatype::Complex { component_size, .. } => Ok(usize::from(*component_size) * 2),
        Datatype::String {
            size: StringSize::Fixed(len),
            ..
        } => Ok(*len as usize),
        Datatype::Compound { size, .. } | Datatype::Opaque { size, .. } => Ok(*size as usize),
    }
}

fn read_ordered_bytes<const N: usize>(bytes: &[u8], byte_order: ByteOrder) -> Result<[u8; N]> {
    require_len(bytes, N, "numeric value")?;
    let mut out = [0u8; N];
    out.copy_from_slice(&bytes[..N]);
    #[cfg(target_endian = "little")]
    if byte_order == ByteOrder::BigEndian {
        out.reverse();
    }
    #[cfg(target_endian = "big")]
    if byte_order == ByteOrder::LittleEndian {
        out.reverse();
    }
    Ok(out)
}

fn require_len(bytes: &[u8], needed: usize, context: &str) -> Result<()> {
    if bytes.len() < needed {
        return Err(Error::InvalidData(format!(
            "{context} too short: need {needed} bytes, have {}",
            bytes.len()
        )));
    }
    Ok(())
}

fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

fn checked_add_usize(left: usize, right: usize, context: &str) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| Error::InvalidData(format!("{context} overflowed usize")))
}

fn checked_mul_usize(left: usize, right: usize, context: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| Error::InvalidData(format!("{context} overflowed usize")))
}

fn checked_product_u64(values: &[u64], context: &str) -> Result<usize> {
    let mut product = 1usize;
    for &value in values {
        product = checked_mul_usize(product, checked_usize(value, context)?, context)?;
    }
    Ok(product)
}
