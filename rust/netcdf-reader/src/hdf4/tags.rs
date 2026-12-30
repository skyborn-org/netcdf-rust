//! HDF4 tag definitions, number types, SDD/NDG/CAL/FV, Vdata (`VH`/`VS`), and Vgroup (`VG`) parsers.

use crate::error::{Error, Result};
use crate::text::{decode_bytes_lossless, trim_trailing_nuls};
use crate::types::{NcAttrValue, NcAttribute, NcByteOrder, NcType};

pub(crate) const DFTAG_LINKED: u16 = 20;
pub(crate) const DFTAG_COMPRESSED: u16 = 40;
pub(crate) const DFTAG_VLINKED: u16 = 50;
pub(crate) const DFTAG_VLINKED_DATA: u16 = 51;
pub(crate) const DFTAG_NT: u16 = 106;

pub(crate) const DFTAG_SDG: u16 = 700;
pub(crate) const DFTAG_SDD: u16 = 701;
pub(crate) const DFTAG_SD: u16 = 702;
pub(crate) const DFTAG_SDS: u16 = 703;
pub(crate) const DFTAG_SDL: u16 = 704;
pub(crate) const DFTAG_SDU: u16 = 705;
pub(crate) const DFTAG_SDF: u16 = 706;
pub(crate) const DFTAG_SDC: u16 = 708;
pub(crate) const DFTAG_NDG: u16 = 720;
pub(crate) const DFTAG_CAL: u16 = 731;
pub(crate) const DFTAG_FV: u16 = 732;

pub(crate) const DFTAG_VH: u16 = 1962;
pub(crate) const DFTAG_VS: u16 = 1963;
pub(crate) const DFTAG_VG: u16 = 1965;

const DFNT_LITEND: u32 = 0x4000;
const DFNT_MASK: u32 = 0x0FFF;

const DFNT_UCHAR8: u32 = 3;
const DFNT_CHAR8: u32 = 4;
const DFNT_FLOAT32: u32 = 5;
const DFNT_FLOAT64: u32 = 6;
const DFNT_INT8: u32 = 20;
const DFNT_UINT8: u32 = 21;
const DFNT_INT16: u32 = 22;
const DFNT_UINT16: u32 = 23;
const DFNT_INT32: u32 = 24;
const DFNT_UINT32: u32 = 25;
const DFNT_INT64: u32 = 26;
const DFNT_UINT64: u32 = 27;

const DFNTI_IBO: u8 = 4;
const DFNTF_VAX: u8 = 2;
const DFNTF_PC: u8 = 4;
const DFNC_LITEND_FLAG: u8 = 0x40;

#[inline]
pub(crate) fn read_u16_be(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes.get(off..off + 2).ok_or_else(|| {
        Error::InvalidData(format!("HDF4 metadata truncated reading u16 at {off}"))
    })?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
pub(crate) fn read_u32_be(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes.get(off..off + 4).ok_or_else(|| {
        Error::InvalidData(format!("HDF4 metadata truncated reading u32 at {off}"))
    })?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub(crate) fn read_f64_be(bytes: &[u8], off: usize) -> Result<f64> {
    let slice = bytes.get(off..off + 8).ok_or_else(|| {
        Error::InvalidData(format!("HDF4 metadata truncated reading f64 at {off}"))
    })?;
    Ok(f64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Map an HDF4 `DFNT_*` base code to `NcType`.
pub(crate) fn dfnt_code_to_nc_type(code: u32) -> Result<NcType> {
    match code & DFNT_MASK {
        DFNT_CHAR8 => Ok(NcType::Char),
        DFNT_UCHAR8 | DFNT_UINT8 => Ok(NcType::UByte),
        DFNT_INT8 => Ok(NcType::Byte),
        DFNT_INT16 => Ok(NcType::Short),
        DFNT_UINT16 => Ok(NcType::UShort),
        DFNT_INT32 => Ok(NcType::Int),
        DFNT_UINT32 => Ok(NcType::UInt),
        DFNT_INT64 => Ok(NcType::Int64),
        DFNT_UINT64 => Ok(NcType::UInt64),
        DFNT_FLOAT32 => Ok(NcType::Float),
        DFNT_FLOAT64 => Ok(NcType::Double),
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported HDF4 number type code {other}"
        ))),
    }
}

/// Decode a 32-bit `DFNT_*` value into `(NcType, NcByteOrder)`.
pub(crate) fn parse_dfnt_u32(nt: u32) -> Result<(NcType, NcByteOrder)> {
    let dtype = dfnt_code_to_nc_type(nt)?;
    let order = if (nt & DFNT_LITEND) != 0 {
        NcByteOrder::Little
    } else {
        NcByteOrder::Big
    };
    Ok((dtype, order))
}

/// Decode a 4-byte `DFTAG_NT (106)` payload into `(NcType, NcByteOrder)`.
pub(crate) fn parse_dftag_nt(bytes: &[u8]) -> Result<(NcType, NcByteOrder)> {
    if bytes.len() < 4 {
        return Err(Error::InvalidData(
            "HDF4 DFTAG_NT payload shorter than 4 bytes".to_string(),
        ));
    }
    let type_code = u32::from(bytes[1]);
    let subclass = bytes[3];
    let dtype = dfnt_code_to_nc_type(type_code)?;
    if matches!(dtype, NcType::Float | NcType::Double) && subclass == DFNTF_VAX {
        return Err(Error::UnsupportedFeature(
            "HDF4 VAX floating-point representation is not supported".to_string(),
        ));
    }
    let is_le = match dtype {
        NcType::Byte | NcType::UByte | NcType::Char => false,
        NcType::Float | NcType::Double => {
            subclass == DFNTF_PC || (subclass & DFNC_LITEND_FLAG) != 0
        }
        _ => subclass == DFNTI_IBO || (subclass & DFNC_LITEND_FLAG) != 0,
    };
    let order = if is_le {
        NcByteOrder::Little
    } else {
        NcByteOrder::Big
    };
    Ok((dtype, order))
}

/// Parsed `DFTAG_SDD (701)` Scientific Data Dimension Record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SddInfo {
    pub(crate) dims: Vec<u32>,
    pub(crate) data_nt_ref: (u16, u16),
    pub(crate) scale_nt_refs: Vec<(u16, u16)>,
}

pub(crate) fn parse_sdd(bytes: &[u8]) -> Result<SddInfo> {
    let rank = usize::from(read_u16_be(bytes, 0)?);
    let expected = 6usize
        .checked_add(
            rank.checked_mul(8)
                .ok_or_else(|| Error::InvalidData("HDF4 DFTAG_SDD rank overflow".to_string()))?,
        )
        .ok_or_else(|| Error::InvalidData("HDF4 DFTAG_SDD size overflow".to_string()))?;
    if bytes.len() < expected {
        return Err(Error::InvalidData(format!(
            "HDF4 DFTAG_SDD truncated: need {expected} bytes for rank {rank}, got {}",
            bytes.len()
        )));
    }
    let mut dims = Vec::with_capacity(rank);
    let mut pos = 2usize;
    for _ in 0..rank {
        dims.push(read_u32_be(bytes, pos)?);
        pos += 4;
    }
    let nt_tag = read_u16_be(bytes, pos)?;
    let nt_ref = read_u16_be(bytes, pos + 2)?;
    pos += 4;
    let mut scale_nt_refs = Vec::with_capacity(rank);
    for _ in 0..rank {
        let stag = read_u16_be(bytes, pos)?;
        let sref = read_u16_be(bytes, pos + 2)?;
        scale_nt_refs.push((stag, sref));
        pos += 4;
    }
    Ok(SddInfo {
        dims,
        data_nt_ref: (nt_tag, nt_ref),
        scale_nt_refs,
    })
}

/// Parse `DFTAG_NDG (720)` or `DFTAG_SDG (700)` into `(tag, ref)` member pairs.
pub(crate) fn parse_tag_ref_list(bytes: &[u8]) -> Result<Vec<(u16, u16)>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::InvalidData(format!(
            "HDF4 NDG/SDG tag-ref table length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push((
            u16::from_be_bytes([chunk[0], chunk[1]]),
            u16::from_be_bytes([chunk[2], chunk[3]]),
        ));
    }
    Ok(out)
}

/// Parsed `DFTAG_CAL (731)` calibration record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CalInfo {
    pub(crate) scale_factor: f64,
    pub(crate) add_offset: f64,
}

pub(crate) fn parse_cal(bytes: &[u8]) -> Result<CalInfo> {
    if bytes.len() < 36 {
        return Err(Error::InvalidData(format!(
            "HDF4 DFTAG_CAL payload truncated: expected 36 bytes, got {}",
            bytes.len()
        )));
    }
    Ok(CalInfo {
        scale_factor: read_f64_be(bytes, 0)?,
        add_offset: read_f64_be(bytes, 16)?,
    })
}

/// Parsed `DFTAG_VG (1965)` Vgroup record.
#[derive(Debug, Clone)]
pub(crate) struct VgroupInfo {
    pub(crate) members: Vec<(u16, u16)>,
    pub(crate) name: String,
    pub(crate) class: String,
}

pub(crate) fn parse_vgroup(bytes: &[u8]) -> Result<VgroupInfo> {
    let n_entries = usize::from(read_u16_be(bytes, 0)?);
    let refs_off =
        2usize
            .checked_add(n_entries.checked_mul(2).ok_or_else(|| {
                Error::InvalidData("HDF4 Vgroup entry count overflow".to_string())
            })?)
            .ok_or_else(|| Error::InvalidData("HDF4 Vgroup offset overflow".to_string()))?;
    let mut pos = refs_off
        .checked_add(n_entries * 2)
        .ok_or_else(|| Error::InvalidData("HDF4 Vgroup offset overflow".to_string()))?;
    if bytes.len() < pos + 4 {
        return Err(Error::InvalidData("HDF4 Vgroup truncated".to_string()));
    }

    let mut members = Vec::with_capacity(n_entries);
    for i in 0..n_entries {
        let tag = read_u16_be(bytes, 2 + i * 2)?;
        let ref_id = read_u16_be(bytes, refs_off + i * 2)?;
        members.push((tag, ref_id));
    }

    let name_len = usize::from(read_u16_be(bytes, pos)?);
    pos += 2;
    let name_end = pos
        .checked_add(name_len)
        .ok_or_else(|| Error::InvalidData("HDF4 Vgroup name length overflow".to_string()))?;
    let name_bytes = bytes
        .get(pos..name_end)
        .ok_or_else(|| Error::InvalidData("HDF4 Vgroup name truncated".to_string()))?;
    let name = decode_bytes_lossless(trim_trailing_nuls(name_bytes), None);
    pos = name_end;

    let class_len = usize::from(read_u16_be(bytes, pos)?);
    pos += 2;
    let class_end = pos
        .checked_add(class_len)
        .ok_or_else(|| Error::InvalidData("HDF4 Vgroup class length overflow".to_string()))?;
    let class_bytes = bytes
        .get(pos..class_end)
        .ok_or_else(|| Error::InvalidData("HDF4 Vgroup class truncated".to_string()))?;
    let class = decode_bytes_lossless(trim_trailing_nuls(class_bytes), None);

    Ok(VgroupInfo {
        members,
        name,
        class,
    })
}

#[derive(Debug, Clone)]
pub(crate) struct VdataField {
    pub(crate) field_type: u16,
    pub(crate) isize_bytes: u16,
    pub(crate) offset: u16,
    pub(crate) name: String,
}

#[derive(Debug, Clone)]
pub(crate) struct VdataHeader {
    pub(crate) interlace: u16,
    pub(crate) nentries: u32,
    pub(crate) vsize: u16,
    pub(crate) fields: Vec<VdataField>,
    pub(crate) name: String,
    pub(crate) class: String,
}

pub(crate) fn parse_vdata_header(bytes: &[u8]) -> Result<VdataHeader> {
    if bytes.len() < 10 {
        return Err(Error::InvalidData(
            "HDF4 VH header shorter than 10 bytes".into(),
        ));
    }
    let interlace = read_u16_be(bytes, 0)?;
    let nentries = read_u32_be(bytes, 2)?;
    let vsize = read_u16_be(bytes, 6)?;
    let nfields = usize::from(read_u16_be(bytes, 8)?);
    if nfields > 4096 {
        return Err(Error::InvalidData(format!(
            "HDF4 VH field count {nfields} exceeds safety limit"
        )));
    }
    let arrays_len = nfields * 8;
    let mut pos = 10usize + arrays_len;
    if bytes.len() < pos {
        return Err(Error::InvalidData(
            "HDF4 VH field descriptors truncated".into(),
        ));
    }

    let mut fields = Vec::with_capacity(nfields);
    for i in 0..nfields {
        let field_type = read_u16_be(bytes, 10 + i * 2)?;
        let isize_bytes = read_u16_be(bytes, 10 + nfields * 2 + i * 2)?;
        let offset = read_u16_be(bytes, 10 + nfields * 4 + i * 2)?;
        let _order = read_u16_be(bytes, 10 + nfields * 6 + i * 2)?;
        fields.push(VdataField {
            field_type,
            isize_bytes,
            offset,
            name: String::new(),
        });
    }

    for field in &mut fields {
        let flen = usize::from(read_u16_be(bytes, pos)?);
        pos += 2;
        let fend = pos
            .checked_add(flen)
            .ok_or_else(|| Error::InvalidData("HDF4 VH field name length overflow".into()))?;
        let fbytes = bytes
            .get(pos..fend)
            .ok_or_else(|| Error::InvalidData("HDF4 VH field name truncated".into()))?;
        field.name = decode_bytes_lossless(trim_trailing_nuls(fbytes), None);
        pos = fend;
    }

    let name_len = usize::from(read_u16_be(bytes, pos)?);
    pos += 2;
    let name_end = pos
        .checked_add(name_len)
        .ok_or_else(|| Error::InvalidData("HDF4 VH name length overflow".into()))?;
    let name_bytes = bytes
        .get(pos..name_end)
        .ok_or_else(|| Error::InvalidData("HDF4 VH name truncated".into()))?;
    let name = decode_bytes_lossless(trim_trailing_nuls(name_bytes), None);
    pos = name_end;

    let class_len = usize::from(read_u16_be(bytes, pos)?);
    pos += 2;
    let class_end = pos
        .checked_add(class_len)
        .ok_or_else(|| Error::InvalidData("HDF4 VH class length overflow".into()))?;
    let class_bytes = bytes
        .get(pos..class_end)
        .ok_or_else(|| Error::InvalidData("HDF4 VH class truncated".into()))?;
    let class = decode_bytes_lossless(trim_trailing_nuls(class_bytes), None);

    Ok(VdataHeader {
        interlace,
        nentries,
        vsize,
        fields,
        name,
        class,
    })
}

/// Extract raw bytes of field `field_idx` across all `nentries` records of a Vdata.
pub(crate) fn extract_vdata_field_bytes(
    vh: &VdataHeader,
    vs: &[u8],
    field_idx: usize,
) -> Result<Vec<u8>> {
    let field = vh.fields.get(field_idx).ok_or_else(|| {
        Error::InvalidData(format!("HDF4 Vdata field index {field_idx} out of bounds"))
    })?;
    let nentries = usize::try_from(vh.nentries)
        .map_err(|_| Error::InvalidData("HDF4 Vdata entry count exceeds usize".into()))?;
    let fsize = usize::from(field.isize_bytes);
    let total = nentries
        .checked_mul(fsize)
        .ok_or_else(|| Error::InvalidData("HDF4 Vdata field byte size overflow".into()))?;
    if nentries == 0 || fsize == 0 {
        return Ok(Vec::new());
    }

    if vh.interlace == 0 {
        let stride = usize::from(vh.vsize);
        let foff = usize::from(field.offset);
        if vh.fields.len() == 1 && foff == 0 && stride == fsize {
            let slice = vs.get(..total).ok_or_else(|| {
                Error::InvalidData(format!(
                    "HDF4 Vdata '{}' payload truncated: expected {total}, got {}",
                    vh.name,
                    vs.len()
                ))
            })?;
            return Ok(slice.to_vec());
        }
        let mut out = Vec::with_capacity(total);
        for rec in 0..nentries {
            let start = rec
                .checked_mul(stride)
                .and_then(|base| base.checked_add(foff))
                .ok_or_else(|| Error::InvalidData("HDF4 Vdata record offset overflow".into()))?;
            let end = start
                .checked_add(fsize)
                .ok_or_else(|| Error::InvalidData("HDF4 Vdata record end overflow".into()))?;
            let chunk = vs.get(start..end).ok_or_else(|| {
                Error::InvalidData(format!("HDF4 Vdata '{}' record {rec} truncated", vh.name))
            })?;
            out.extend_from_slice(chunk);
        }
        Ok(out)
    } else {
        // NO_INTERLACE (1): all records for field 0, then field 1, ...
        let mut field_base = 0usize;
        for f in &vh.fields[..field_idx] {
            let span = nentries
                .checked_mul(usize::from(f.isize_bytes))
                .ok_or_else(|| Error::InvalidData("HDF4 Vdata field offset overflow".into()))?;
            field_base = field_base
                .checked_add(span)
                .ok_or_else(|| Error::InvalidData("HDF4 Vdata field offset overflow".into()))?;
        }
        let end = field_base
            .checked_add(total)
            .ok_or_else(|| Error::InvalidData("HDF4 Vdata field end overflow".into()))?;
        let slice = vs.get(field_base..end).ok_or_else(|| {
            Error::InvalidData(format!(
                "HDF4 Vdata '{}' field {field_idx} truncated",
                vh.name
            ))
        })?;
        Ok(slice.to_vec())
    }
}

/// Decode raw bytes of a given `(NcType, NcByteOrder)` into an [`NcAttrValue`].
pub(crate) fn decode_bytes_as_attr_value(
    raw: &[u8],
    dtype: &NcType,
    order: NcByteOrder,
) -> Result<NcAttrValue> {
    let le = order == NcByteOrder::Little;
    match dtype {
        NcType::Char => {
            let trimmed = trim_trailing_nuls(raw);
            Ok(NcAttrValue::Chars(decode_bytes_lossless(trimmed, None)))
        }
        NcType::Byte => Ok(NcAttrValue::Bytes(raw.iter().map(|&b| b as i8).collect())),
        NcType::UByte => Ok(NcAttrValue::UBytes(raw.to_vec())),
        NcType::Short => Ok(NcAttrValue::Shorts(
            raw.chunks_exact(2)
                .map(|c| {
                    let a = [c[0], c[1]];
                    if le {
                        i16::from_le_bytes(a)
                    } else {
                        i16::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::UShort => Ok(NcAttrValue::UShorts(
            raw.chunks_exact(2)
                .map(|c| {
                    let a = [c[0], c[1]];
                    if le {
                        u16::from_le_bytes(a)
                    } else {
                        u16::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::Int => Ok(NcAttrValue::Ints(
            raw.chunks_exact(4)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3]];
                    if le {
                        i32::from_le_bytes(a)
                    } else {
                        i32::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::UInt => Ok(NcAttrValue::UInts(
            raw.chunks_exact(4)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3]];
                    if le {
                        u32::from_le_bytes(a)
                    } else {
                        u32::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::Int64 => Ok(NcAttrValue::Int64s(
            raw.chunks_exact(8)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    if le {
                        i64::from_le_bytes(a)
                    } else {
                        i64::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::UInt64 => Ok(NcAttrValue::UInt64s(
            raw.chunks_exact(8)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    if le {
                        u64::from_le_bytes(a)
                    } else {
                        u64::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::Float => Ok(NcAttrValue::Floats(
            raw.chunks_exact(4)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3]];
                    if le {
                        f32::from_le_bytes(a)
                    } else {
                        f32::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        NcType::Double => Ok(NcAttrValue::Doubles(
            raw.chunks_exact(8)
                .map(|c| {
                    let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    if le {
                        f64::from_le_bytes(a)
                    } else {
                        f64::from_be_bytes(a)
                    }
                })
                .collect(),
        )),
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported HDF4 attribute type {other:?}"
        ))),
    }
}

/// Decode an `Attr0.0` Vdata into an [`NcAttribute`].
pub(crate) fn decode_attr_vdata(vh: &VdataHeader, vs: &[u8]) -> Result<NcAttribute> {
    let field = vh.fields.first().ok_or_else(|| {
        Error::InvalidData(format!("HDF4 attribute Vdata '{}' has no fields", vh.name))
    })?;
    let (dtype, order) = parse_dfnt_u32(u32::from(field.field_type))?;
    let raw = extract_vdata_field_bytes(vh, vs, 0)?;
    let value = decode_bytes_as_attr_value(&raw, &dtype, order)?;
    Ok(NcAttribute {
        name: vh.name.clone(),
        value,
    })
}

/// Decode a `DimVal0.0` / `DimVal0.1` Vdata into its scalar dimension size.
pub(crate) fn decode_dimval_size(vh: &VdataHeader, vs: &[u8]) -> Result<u64> {
    let raw = extract_vdata_field_bytes(vh, vs, 0)?;
    let field = vh.fields.first().ok_or_else(|| {
        Error::InvalidData(format!("HDF4 DimVal Vdata '{}' has no fields", vh.name))
    })?;
    let (dtype, order) = parse_dfnt_u32(u32::from(field.field_type))?;
    let val = decode_bytes_as_attr_value(&raw, &dtype, order)?;
    match val {
        NcAttrValue::Ints(v) if !v.is_empty() => Ok(u64::try_from(v[0].max(0)).unwrap_or(0)),
        NcAttrValue::UInts(v) if !v.is_empty() => Ok(u64::from(v[0])),
        NcAttrValue::Shorts(v) if !v.is_empty() => Ok(u64::try_from(v[0].max(0)).unwrap_or(0)),
        NcAttrValue::UShorts(v) if !v.is_empty() => Ok(u64::from(v[0])),
        NcAttrValue::Int64s(v) if !v.is_empty() => Ok(u64::try_from(v[0].max(0)).unwrap_or(0)),
        NcAttrValue::UInt64s(v) if !v.is_empty() => Ok(v[0]),
        _ => Err(Error::InvalidData(format!(
            "unexpected HDF4 DimVal Vdata '{}' value",
            vh.name
        ))),
    }
}

/// One entry in a `_HDF_CHK_TBL_` chunk-table Vdata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkTableEntry {
    pub(crate) origin: Vec<u64>,
    pub(crate) chk_tag: u16,
    pub(crate) chk_ref: u16,
}

/// Decode `_HDF_CHK_TBL_` Vdata records into chunk entries.
pub(crate) fn decode_chunk_table(
    vh: &VdataHeader,
    vs: &[u8],
    ndims: usize,
) -> Result<Vec<ChunkTableEntry>> {
    let origin_idx = vh
        .fields
        .iter()
        .position(|f| f.name == "origin")
        .unwrap_or(0);
    let tag_idx = vh
        .fields
        .iter()
        .position(|f| f.name == "chk_tag")
        .unwrap_or(1);
    let ref_idx = vh
        .fields
        .iter()
        .position(|f| f.name == "chk_ref")
        .unwrap_or(2);

    let origin_raw = extract_vdata_field_bytes(vh, vs, origin_idx)?;
    let tag_raw = extract_vdata_field_bytes(vh, vs, tag_idx)?;
    let ref_raw = extract_vdata_field_bytes(vh, vs, ref_idx)?;

    let nentries = usize::try_from(vh.nentries)
        .map_err(|_| Error::InvalidData("HDF4 chunk table entry count exceeds usize".into()))?;
    let expected_origin = nentries
        .checked_mul(ndims)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::InvalidData("HDF4 chunk table origin size overflow".into()))?;
    if origin_raw.len() < expected_origin
        || tag_raw.len() < nentries * 2
        || ref_raw.len() < nentries * 2
    {
        return Err(Error::InvalidData(
            "HDF4 _HDF_CHK_TBL_ payload shorter than declared entries".into(),
        ));
    }

    let mut entries = Vec::with_capacity(nentries);
    for i in 0..nentries {
        let mut origin = Vec::with_capacity(ndims);
        for d in 0..ndims {
            let off = (i * ndims + d) * 4;
            let coord = i32::from_be_bytes([
                origin_raw[off],
                origin_raw[off + 1],
                origin_raw[off + 2],
                origin_raw[off + 3],
            ]);
            let coord_u64 = u64::try_from(coord).map_err(|_| {
                Error::InvalidData(format!("negative HDF4 chunk origin coordinate {coord}"))
            })?;
            origin.push(coord_u64);
        }
        let chk_tag = u16::from_be_bytes([tag_raw[i * 2], tag_raw[i * 2 + 1]]);
        let chk_ref = u16::from_be_bytes([ref_raw[i * 2], ref_raw[i * 2 + 1]]);
        entries.push(ChunkTableEntry {
            origin,
            chk_tag,
            chk_ref,
        });
    }
    Ok(entries)
}
