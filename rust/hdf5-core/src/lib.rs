//! Shared HDF5 format model used by reader and writer crates.

pub mod bitshuffle;
pub mod blosc;
pub mod bzip2;
pub mod codec;
pub mod fletcher32;
pub mod float16;
pub mod jpegls;
pub mod lz4_frame;
pub mod lzf;
pub mod security;
pub mod shuffle;
pub mod sz3;
pub mod vds;
pub mod xxh64;
pub mod zfp;
pub mod zstd;

pub use codec::{
    format_filter_id, registered_filter_name, CodecError, CodecResult, FilterCapability,
    FloatElemKind, FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2, FILTER_DEFLATE,
    FILTER_FCIDECOMP, FILTER_FCIDECOMP_JPEGLS, FILTER_FLETCHER32, FILTER_JPEG, FILTER_LZ4,
    FILTER_LZF, FILTER_LZO, FILTER_MAFISC, FILTER_NBIT, FILTER_NDZIP, FILTER_SCALEOFFSET,
    FILTER_SHUFFLE, FILTER_SNAPPY, FILTER_SPERR, FILTER_SZ, FILTER_SZ3, FILTER_SZIP, FILTER_VBZ,
    FILTER_ZFP, FILTER_ZSTD,
};
pub use fletcher32::fletcher32;
pub use security::{
    SecurityLimits, SecurityState, DEFAULT_MAX_ATTRS_PER_OBJECT, DEFAULT_MAX_EXTERNAL_FILE_OPENS,
    DEFAULT_MAX_EXTERNAL_LINK_DEPTH, DEFAULT_MAX_FILTER_EXPANSION_RATIO, DEFAULT_MAX_GROUPS,
    DEFAULT_MAX_GROUP_DEPTH, DEFAULT_MAX_STRING_BYTES, DEFAULT_MAX_TOTAL_ALLOC_BYTES,
    DEFAULT_MAX_VISITED_OBJECTS, DEFAULT_MAX_VLEN_ELEMENTS, DEFAULT_SECURITY_MAX_CHUNK_BYTES,
    UNTRUSTED_MAX_ATTRS_PER_OBJECT, UNTRUSTED_MAX_CHUNK_BYTES, UNTRUSTED_MAX_EXTERNAL_FILE_OPENS,
    UNTRUSTED_MAX_EXTERNAL_LINK_DEPTH, UNTRUSTED_MAX_FILTER_EXPANSION_RATIO, UNTRUSTED_MAX_GROUPS,
    UNTRUSTED_MAX_GROUP_DEPTH, UNTRUSTED_MAX_STRING_BYTES, UNTRUSTED_MAX_TOTAL_ALLOC_BYTES,
    UNTRUSTED_MAX_VISITED_OBJECTS, UNTRUSTED_MAX_VLEN_ELEMENTS,
};
pub use vds::{
    decode_virtual_mappings, encode_virtual_layout_message, encode_virtual_mappings,
    expand_vds_block_template, has_printf_block_token, MissingSourcePolicy, VdsView,
    VirtualMapping, VirtualSelection, VDS_LAYOUT_CLASS, VDS_LAYOUT_VERSION,
};
pub use xxh64::xxh64;

use std::fmt;

/// Errors produced by shared HDF5 model helpers.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid data: {0}")]
    InvalidData(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Jenkins lookup3 `hashlittle2` used by HDF5 metadata checksums.
///
/// HDF5 uses this checksum for superblock v2/v3, object header v2,
/// B-tree v2, extensible-array, fixed-array, fractal-heap, and shared-message
/// metadata blocks. This is a direct translation of Bob Jenkins'
/// lookup3.c `hashlittle2` with both init values set to zero.
pub fn jenkins_lookup3(data: &[u8]) -> u32 {
    let len = data.len();
    let mut a: u32 = 0xdeadbeef_u32.wrapping_add(len as u32);
    let mut b: u32 = a;
    let mut c: u32 = a;
    let mut offset = 0;

    while offset + 12 < len {
        a = a.wrapping_add(u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]));
        b = b.wrapping_add(u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]));
        c = c.wrapping_add(u32::from_le_bytes([
            data[offset + 8],
            data[offset + 9],
            data[offset + 10],
            data[offset + 11],
        ]));
        jenkins_mix(&mut a, &mut b, &mut c);
        offset += 12;
    }

    let remaining = len - offset;
    if remaining > 0 {
        let mut tail_a: u32 = 0;
        let mut tail_b: u32 = 0;
        let mut tail_c: u32 = 0;

        for i in 0..remaining.min(4) {
            tail_a |= (data[offset + i] as u32) << (i * 8);
        }
        if remaining > 4 {
            for i in 4..remaining.min(8) {
                tail_b |= (data[offset + i] as u32) << ((i - 4) * 8);
            }
        }
        if remaining > 8 {
            for i in 8..remaining {
                tail_c |= (data[offset + i] as u32) << ((i - 8) * 8);
            }
        }

        a = a.wrapping_add(tail_a);
        b = b.wrapping_add(tail_b);
        c = c.wrapping_add(tail_c);
        jenkins_final_mix(&mut a, &mut b, &mut c);
    }

    c
}

#[inline]
fn jenkins_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= c.rotate_left(4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= a.rotate_left(6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= b.rotate_left(8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= c.rotate_left(16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= a.rotate_left(19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= b.rotate_left(4);
    *b = b.wrapping_add(*a);
}

#[inline]
fn jenkins_final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(14));
    *a ^= *c;
    *a = a.wrapping_sub(c.rotate_left(11));
    *b ^= *a;
    *b = b.wrapping_sub(a.rotate_left(25));
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(16));
    *a ^= *c;
    *a = a.wrapping_sub(c.rotate_left(4));
    *b ^= *a;
    *b = b.wrapping_sub(a.rotate_left(14));
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(24));
}

/// Byte order for numeric data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    LittleEndian,
    BigEndian,
}

impl fmt::Display for ByteOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ByteOrder::LittleEndian => write!(f, "little-endian"),
            ByteOrder::BigEndian => write!(f, "big-endian"),
        }
    }
}

/// How a string's length is determined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringSize {
    /// Fixed-length, padded to `n` bytes.
    Fixed(u32),
    /// Variable-length.
    Variable,
}

/// String character encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringEncoding {
    Ascii,
    Utf8,
}

/// String padding type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringPadding {
    NullTerminate,
    NullPad,
    SpacePad,
}

/// HDF5 variable-length datatype flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarLenKind {
    /// Variable-length sequence of values.
    Sequence,
    /// Variable-length string.
    String,
    /// Unknown HDF5 vlen kind; retained for metadata fidelity.
    Unknown(u8),
}

/// A field within a compound datatype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompoundField {
    pub name: String,
    pub byte_offset: u32,
    pub datatype: Datatype,
}

/// A member of an enumeration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumMember {
    pub name: String,
    pub value: Vec<u8>,
}

/// HDF5 reference type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceType {
    /// Legacy object reference (`H5R_OBJECT` / v0-v1).
    Object,
    /// Legacy dataset region reference (`H5R_DATASET_REGION` / v0-v1).
    DatasetRegion,
    /// HDF5 1.12+ object reference (`H5R_OBJECT2`).
    Object2,
    /// HDF5 1.12+ dataset region reference (`H5R_DATASET_REGION2`).
    DatasetRegion2,
    /// HDF5 1.12+ attribute reference (`H5R_ATTR`).
    Attribute,
}

/// Describes the element type of a dataset or attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Datatype {
    FixedPoint {
        size: u8,
        signed: bool,
        byte_order: ByteOrder,
    },
    FloatingPoint {
        size: u8,
        byte_order: ByteOrder,
    },
    /// Brain floating-point 16-bit layout `(2, 0, 16, 7, 8, 0, 7, 127)`.
    BFloat16 {
        byte_order: ByteOrder,
    },
    /// Native HDF5 2.0 `H5T_COMPLEX` (class 11) with matching real/imag float components.
    Complex {
        component_size: u8,
        byte_order: ByteOrder,
    },
    String {
        size: StringSize,
        encoding: StringEncoding,
        padding: StringPadding,
    },
    Compound {
        size: u32,
        fields: Vec<CompoundField>,
    },
    Array {
        base: Box<Datatype>,
        dims: Vec<u64>,
    },
    Enum {
        base: Box<Datatype>,
        members: Vec<EnumMember>,
    },
    VarLen {
        base: Box<Datatype>,
        kind: VarLenKind,
        encoding: StringEncoding,
        padding: StringPadding,
    },
    Opaque {
        size: u32,
        tag: String,
    },
    Reference {
        ref_type: ReferenceType,
        size: u8,
    },
    Bitfield {
        size: u8,
        byte_order: ByteOrder,
    },
}

impl Datatype {
    /// Whether this is an acceptable base type for a variable-length *string*.
    ///
    /// netcdf-c classifies a type as `NC_STRING` from `H5Tget_class == H5T_STRING`
    /// and `H5Tis_variable_str` alone and never inspects the base type
    /// (`libhdf5/hdf5open.c`). Writers differ in what they record there: libhdf5
    /// uses a one-byte integer, rust-hdf5 a one-byte fixed string. Both store one
    /// byte per character, which is how the readers decode the payload, so any
    /// one-byte unit is accepted and wider ones are not.
    pub fn is_vlen_string_base(&self) -> bool {
        matches!(
            self,
            Datatype::FixedPoint { size: 1, .. }
                | Datatype::String {
                    size: StringSize::Fixed(1),
                    ..
                }
        )
    }
}

/// Datatype message payload plus element size from the message header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatatypeMessage {
    pub datatype: Datatype,
    pub size: u32,
}

/// Unlimited dimension sentinel value.
pub const UNLIMITED: u64 = u64::MAX;

/// Superblock v2/v3 status flag marking active write access (`H5F_SUPER_WRITE_ACCESS`).
pub const SB_CONSISTENCY_WRITE_ACCESS: u8 = 0x01;
/// Superblock v3 status flag marking SWMR write access (`H5F_SUPER_SWMR_WRITE_ACCESS`).
pub const SB_CONSISTENCY_SWMR_WRITE_ACCESS: u8 = 0x04;
/// Mask combining active write and SWMR write consistency flag bits.
pub const SB_CONSISTENCY_DIRTY_MASK: u8 =
    SB_CONSISTENCY_WRITE_ACCESS | SB_CONSISTENCY_SWMR_WRITE_ACCESS;

/// Shared HDF5 1.14 Onion VFD (`H5FDonion`) wire-format constants.
pub const ONION_HEADER_SIG: &[u8; 4] = b"OHDH";
pub const ONION_HISTORY_SIG: &[u8; 4] = b"OWHS";
pub const ONION_RECORD_SIG: &[u8; 4] = b"ORRS";
pub const ONION_VERSION_1: u8 = 1;
pub const ONION_HEADER_SIZE: usize = 40;
pub const ONION_HISTORY_FIXED_SIZE: usize = 20;
pub const ONION_RECORD_PTR_SIZE: usize = 20;
pub const ONION_RECORD_FIXED_SIZE: usize = 68;
pub const ONION_INDEX_ENTRY_SIZE: usize = 20;
pub const ONION_FLAG_WRITE_LOCK: u32 = 0x01;
pub const ONION_FLAG_PAGE_ALIGNMENT: u32 = 0x02;
pub const DEFAULT_ONION_PAGE_SIZE: u32 = 4096;
/// Default ceiling on Onion history summary and revision record allocations (64 MiB).
pub const DEFAULT_MAX_ONION_METADATA_BYTES: usize = 64 * 1024 * 1024;

/// Minimum little-endian byte width (`1..=8`) required to encode `value` (HDF5 2.0 `chunk_size_length`).
pub fn min_chunk_size_len(value: u64) -> u8 {
    if value <= 0xff {
        1
    } else if value <= 0xffff {
        2
    } else if value <= 0xff_ffff {
        3
    } else if value <= 0xffff_ffff {
        4
    } else if value <= 0xff_ffff_ffff {
        5
    } else if value <= 0xffff_ffff_ffff {
        6
    } else if value <= 0xff_ffff_ffff_ffff {
        7
    } else {
        8
    }
}

/// Maximum unsigned value representable in `width` little-endian bytes (`1..=8`).
pub fn max_value_for_width(width: u8) -> std::result::Result<u64, String> {
    match width {
        1..=7 => Ok((1u64 << (u32::from(width) * 8)).saturating_sub(1)),
        8 => Ok(u64::MAX),
        other => Err(format!(
            "chunk size field width {other} is outside valid range 1..=8"
        )),
    }
}

/// HDF5 dataspace kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataspaceType {
    Null,
    Scalar,
    Simple,
}

/// Parsed dataspace message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataspaceMessage {
    pub rank: u8,
    pub dims: Vec<u64>,
    pub max_dims: Option<Vec<u64>>,
    pub dataspace_type: DataspaceType,
}

impl DataspaceMessage {
    /// Total number of elements in the dataspace.
    pub fn num_elements(&self) -> Result<u64> {
        if self.dims.is_empty() {
            return Ok(match self.dataspace_type {
                DataspaceType::Scalar => 1,
                _ => 0,
            });
        }
        self.dims.iter().try_fold(1u64, |acc, &dim| {
            acc.checked_mul(dim).ok_or_else(|| {
                Error::InvalidData("dataspace element count overflows u64".to_string())
            })
        })
    }
}

/// Chunk indexing method for v4/v5 layout messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkIndexing {
    SingleChunk {
        filtered_size: u64,
        filters: u32,
    },
    Implicit,
    FixedArray {
        page_bits: u8,
        chunk_size_len: u8,
    },
    ExtensibleArray {
        max_bits: u8,
        index_bits: u8,
        min_pointers: u8,
        min_elements: u8,
        chunk_size_len: u8,
    },
    BTreeV2,
}

/// Raw data storage layout for a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataLayout {
    Compact {
        data: Vec<u8>,
    },
    Contiguous {
        address: u64,
        size: u64,
    },
    Chunked {
        address: u64,
        dims: Vec<u32>,
        element_size: u32,
        chunk_indexing: Option<ChunkIndexing>,
    },
    /// Virtual dataset (v4 layout class 3) pointing at its mapping table in a global heap.
    Virtual {
        heap_address: u64,
        heap_index: u32,
    },
}

/// Parsed data layout message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLayoutMessage {
    pub layout: DataLayout,
}

/// When to write the fill value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillTime {
    IfSet,
    Always,
    Never,
}

/// Parsed fill value message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FillValueMessage {
    pub defined: bool,
    pub fill_time: FillTime,
    pub value: Option<Vec<u8>>,
}

/// A single filter in a filter pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterDescription {
    pub id: u16,
    pub name: Option<String>,
    pub client_data: Vec<u32>,
}

/// Parsed filter pipeline message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterPipelineMessage {
    pub filters: Vec<FilterDescription>,
}

/// A single external raw data file slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFileSlot {
    pub name_offset: u64,
    pub offset: u64,
    pub size: u64,
}

/// Parsed external raw data files message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFilesMessage {
    pub heap_address: u64,
    pub slots: Vec<ExternalFileSlot>,
}

/// Where an HDF5 link points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkTarget {
    Hard { address: u64 },
    Soft { path: String },
    External { filename: String, path: String },
}

/// Parsed link message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkMessage {
    pub name: String,
    pub target: LinkTarget,
    pub creation_order: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlen_string_base_accepts_one_byte_units_only() {
        let int8 = Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        };
        let char1 = Datatype::String {
            size: StringSize::Fixed(1),
            encoding: StringEncoding::Utf8,
            padding: StringPadding::NullTerminate,
        };
        let char2 = Datatype::String {
            size: StringSize::Fixed(2),
            encoding: StringEncoding::Utf8,
            padding: StringPadding::NullTerminate,
        };
        let int16 = Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        };
        assert!(int8.is_vlen_string_base());
        assert!(char1.is_vlen_string_base());
        assert!(!char2.is_vlen_string_base());
        assert!(!int16.is_vlen_string_base());
    }

    #[test]
    fn jenkins_lookup3_is_deterministic() {
        assert_eq!(jenkins_lookup3(b"hello"), jenkins_lookup3(b"hello"));
        assert_ne!(jenkins_lookup3(b"hello"), jenkins_lookup3(b"world"));
    }

    #[test]
    fn jenkins_lookup3_handles_twelve_byte_boundary_like_lookup3() {
        let twelve = [0x5au8; 12];
        let thirteen = [0x5au8; 13];

        assert_ne!(jenkins_lookup3(&twelve), jenkins_lookup3(&thirteen));
        assert_eq!(jenkins_lookup3(&twelve), jenkins_lookup3(&twelve));
    }

    #[test]
    fn fletcher32_is_deterministic() {
        let data = [0x01, 0x02, 0x03, 0x04];

        assert_eq!(fletcher32(&data), fletcher32(&data));
    }

    #[test]
    fn fletcher32_matches_known_reference() {
        let data = [0x00, 0x01, 0x00, 0x02];

        assert_eq!(fletcher32(&data), 0x0004_0003);
    }

    #[test]
    fn fletcher32_handles_trailing_odd_byte_like_libhdf5() {
        // H5_checksum_fletcher32 folds a trailing odd byte in as the high
        // half of a final 16-bit word.
        let data = [0x01, 0x02, 0x03];

        assert_eq!(fletcher32(&data), 0x0504_0402);
    }
}
