//! HDF5 object, dataset-region, and attribute reference decoding (v0/v1 and 1.12+ v2).
//!
//! Legacy references:
//! - `H5R_OBJECT` (`offset_size` bytes): file address of target object header.
//! - `H5R_DATASET_REGION` (12 bytes for 8-byte offsets): global heap ID (`addr`, `index`)
//!   pointing at `[object_addr: offset_size][serialized H5S selection]`.
//!
//! HDF5 1.12+ references (`H5T_STD_REF`):
//! - Blob header byte `flags` (`0x08` = local file), target object address, and
//!   optional serialized `H5S` selection (`H5R_DATASET_REGION2`) or attribute name
//!   (`H5R_ATTR`).

use hdf5_core::SecurityLimits;

use crate::error::{Error, Result};
use crate::io::Cursor;

/// Maximum dataspace rank permitted by the HDF5 specification (`H5S_MAX_RANK`).
const MAX_SELECTION_RANK: usize = 32;

/// One `[starts, blocks]` hyper-rectangle in a multi-block `H5S_SEL_HYPERSLABS` v1 selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HyperslabBlock {
    pub starts: Vec<u64>,
    pub blocks: Vec<u64>,
}

/// Decoded HDF5 dataspace selection embedded in region references and VDS mappings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionSelection {
    None,
    All,
    Hyperslab {
        rank: usize,
        starts: Vec<u64>,
        strides: Vec<u64>,
        counts: Vec<u64>,
        blocks: Vec<u64>,
    },
    /// Multi-block (`num_blocks > 1`) `H5S_SEL_HYPERSLABS` v1 selection.
    HyperslabBlocks {
        rank: usize,
        blocks: Vec<HyperslabBlock>,
    },
    Points {
        rank: usize,
        points: Vec<Vec<u64>>,
    },
}

/// Decoded HDF5 reference target (legacy or 1.12+ `H5T_STD_REF`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodedReference {
    Object {
        address: u64,
    },
    DatasetRegion {
        address: u64,
        selection: RegionSelection,
    },
    Attribute {
        address: u64,
        name: String,
    },
}

/// Read a single legacy object reference (an address) from raw bytes.
pub fn resolve_object_reference(ref_bytes: &[u8], offset_size: u8) -> Result<u64> {
    if ref_bytes.len() < offset_size as usize {
        return Err(Error::InvalidData(format!(
            "object reference too short: need {} bytes, have {}",
            offset_size,
            ref_bytes.len()
        )));
    }
    let mut cursor = Cursor::new(ref_bytes);
    cursor.read_offset(offset_size)
}

/// Read an array of legacy object references from raw bytes.
pub fn read_object_references(raw_data: &[u8], offset_size: u8) -> Result<Vec<u64>> {
    let ref_size = offset_size as usize;
    if ref_size == 0 {
        return Ok(Vec::new());
    }
    let count = raw_data.len() / ref_size;
    let mut refs = Vec::with_capacity(count);
    let mut cursor = Cursor::new(raw_data);
    for _ in 0..count {
        let addr = cursor.read_offset(offset_size)?;
        refs.push(addr);
    }
    Ok(refs)
}

/// Parse a legacy `H5R_DATASET_REGION` heap ID (`(heap_collection_address, object_index)`).
pub fn parse_region_heap_id(ref_bytes: &[u8], offset_size: u8) -> Result<(u64, u32)> {
    let needed = usize::from(offset_size) + 4;
    if ref_bytes.len() < needed {
        return Err(Error::InvalidData(format!(
            "dataset region reference too short: need {needed} bytes, have {}",
            ref_bytes.len()
        )));
    }
    let mut cursor = Cursor::new(ref_bytes);
    let heap_addr = cursor.read_offset(offset_size)?;
    let obj_idx = cursor.read_u32_le()?;
    Ok((heap_addr, obj_idx))
}

/// Decode a legacy `H5R_DATASET_REGION` global-heap payload (`[obj_addr][H5S selection]`).
pub fn decode_region_heap_payload(payload: &[u8], offset_size: u8) -> Result<DecodedReference> {
    decode_region_heap_payload_with_limits(payload, offset_size, None)
}

/// Decode a legacy `H5R_DATASET_REGION` payload enforcing optional [`SecurityLimits`].
pub fn decode_region_heap_payload_with_limits(
    payload: &[u8],
    offset_size: u8,
    security: Option<&SecurityLimits>,
) -> Result<DecodedReference> {
    let mut cursor = Cursor::new(payload);
    let address = cursor.read_offset(offset_size)?;
    let selection = parse_selection_bytes_with_limits(&mut cursor, security)?;
    Ok(DecodedReference::DatasetRegion { address, selection })
}

/// Decode an HDF5 1.12+ `H5T_STD_REF` blob (`H5R_OBJECT2`, `H5R_DATASET_REGION2`, `H5R_ATTR`)
/// given its reference kind code (`0`/`2`=object, `1`/`3`=region, `4`=attr).
pub fn decode_reference_v2_blob(
    blob: &[u8],
    ref_kind: u8,
    offset_size: u8,
) -> Result<DecodedReference> {
    decode_reference_v2_blob_with_limits(blob, ref_kind, offset_size, None)
}

/// Decode an HDF5 1.12+ `H5T_STD_REF` blob enforcing optional [`SecurityLimits`].
pub fn decode_reference_v2_blob_with_limits(
    blob: &[u8],
    ref_kind: u8,
    offset_size: u8,
    security: Option<&SecurityLimits>,
) -> Result<DecodedReference> {
    let mut cursor = Cursor::new(blob);
    let flags = cursor.read_u8()?;
    let _is_native_local = (flags & 0x08) != 0;
    let address = cursor.read_offset(offset_size)?;
    match ref_kind {
        2 | 0 => Ok(DecodedReference::Object { address }),
        3 | 1 => {
            // HDF5 1.12+ H5R_DATASET_REGION2: [flags][addr][sel_len: u32][optional rank/header][H5S_SEL_*].
            if cursor.remaining() >= 4 {
                let sel_len = u64::from(cursor.read_u32_le()?);
                let rem = cursor.remaining();
                if sel_len <= rem && rem.saturating_sub(sel_len) == 4 {
                    let _rank_or_hdr = cursor.read_u32_le()?;
                }
                let take = usize::try_from(sel_len.min(cursor.remaining())).map_err(|_| {
                    Error::InvalidData("region selection length exceeds usize".into())
                })?;
                let sel_bytes = cursor.read_bytes(take)?;
                let mut sel_cursor = Cursor::new(sel_bytes);
                let selection = parse_selection_bytes_with_limits(&mut sel_cursor, security)?;
                return Ok(DecodedReference::DatasetRegion { address, selection });
            }
            let selection = parse_selection_bytes_with_limits(&mut cursor, security)?;
            Ok(DecodedReference::DatasetRegion { address, selection })
        }
        4 => {
            // HDF5 1.12+ H5R_ATTR: [flags][addr][name_len: u16 LE][utf8 bytes (no NUL)].
            let name_len = usize::from(cursor.read_u16_le()?);
            let name_bytes = cursor.read_bytes(name_len)?;
            let name = String::from_utf8_lossy(name_bytes)
                .trim_end_matches('\0')
                .to_string();
            Ok(DecodedReference::Attribute { address, name })
        }
        other => Err(Error::UnsupportedEncoding(format!(
            "unsupported HDF5 1.12+ reference kind {other}"
        ))),
    }
}

fn validate_selection_rank(raw_rank: u32) -> Result<usize> {
    let rank = usize::try_from(raw_rank)
        .map_err(|_| Error::InvalidData("selection rank exceeds platform usize".into()))?;
    if rank > MAX_SELECTION_RANK {
        return Err(Error::InvalidData(format!(
            "selection rank {rank} exceeds HDF5 maximum ({MAX_SELECTION_RANK})"
        )));
    }
    Ok(rank)
}

fn check_selection_bytes_available(
    cursor: &Cursor<'_>,
    needed: Option<u64>,
    label: &str,
) -> Result<()> {
    let needed =
        needed.ok_or_else(|| Error::InvalidData(format!("{label} byte length overflows u64")))?;
    let available = cursor.remaining();
    if needed > available {
        return Err(Error::UnexpectedEof {
            offset: cursor.position(),
            needed,
            available,
        });
    }
    Ok(())
}

/// Parse an HDF5 serialized `H5S_SEL_*` dataspace selection payload (used by
/// dataset region references and HDF5 Virtual Dataset mapping blocks).
pub fn parse_selection_bytes(cursor: &mut Cursor<'_>) -> Result<RegionSelection> {
    parse_selection_bytes_with_limits(cursor, None)
}

/// Parse an HDF5 serialized `H5S_SEL_*` dataspace selection payload while
/// enforcing `H5S_MAX_RANK`, payload bounds, and optional [`SecurityLimits`].
pub fn parse_selection_bytes_with_limits(
    cursor: &mut Cursor<'_>,
    security: Option<&SecurityLimits>,
) -> Result<RegionSelection> {
    let sel_type = cursor.read_u32_le()?;
    match sel_type {
        0 => Ok(RegionSelection::None),
        3 => {
            // H5S_SEL_ALL: type (4) + version (4) + reserved (4) + length (4).
            if cursor.remaining() >= 12 {
                let _version = cursor.read_u32_le()?;
                let _reserved = cursor.read_u32_le()?;
                let _len = cursor.read_u32_le()?;
            }
            Ok(RegionSelection::All)
        }
        2 => {
            // H5S_SEL_HYPERSLABS: type u32, version u32, then version-specific body.
            let sel_version = cursor.read_u32_le()?;
            if sel_version == 1 {
                let _reserved = cursor.read_u32_le()?;
                let _total_len = cursor.read_u32_le()?;
                let rank = validate_selection_rank(cursor.read_u32_le()?)?;
                let num_blocks = cursor.read_u32_le()? as usize;
                if rank == 0 && num_blocks > 0 {
                    return Err(Error::InvalidData(
                        "hyperslab selection with rank 0 cannot contain blocks".into(),
                    ));
                }
                if num_blocks == 0 {
                    return Ok(RegionSelection::Hyperslab {
                        rank,
                        starts: vec![0u64; rank],
                        strides: vec![1u64; rank],
                        counts: vec![0u64; rank],
                        blocks: vec![0u64; rank],
                    });
                }
                let needed = (num_blocks as u64)
                    .checked_mul(rank as u64)
                    .and_then(|n| n.checked_mul(8));
                check_selection_bytes_available(cursor, needed, "hyperslab v1 bounds")?;
                if let Some(limits) = security {
                    if num_blocks > limits.max_vlen_elements {
                        return Err(Error::ResourceLimit(format!(
                            "hyperslab v1 block count {num_blocks} exceeds max_vlen_elements ({})",
                            limits.max_vlen_elements
                        )));
                    }
                    let est_bytes = num_blocks
                        .checked_mul(
                            std::mem::size_of::<HyperslabBlock>().saturating_add(
                                rank.saturating_mul(2 * std::mem::size_of::<u64>()),
                            ),
                        )
                        .ok_or_else(|| {
                            Error::ResourceLimit("hyperslab v1 allocation overflows usize".into())
                        })?;
                    if est_bytes > limits.max_total_alloc_bytes {
                        return Err(Error::ResourceLimit(format!(
                            "hyperslab v1 allocation {est_bytes} exceeds max_total_alloc_bytes ({})",
                            limits.max_total_alloc_bytes
                        )));
                    }
                }
                let read_block =
                    |cursor: &mut Cursor<'_>| -> Result<HyperslabBlock> {
                        let mut starts = Vec::new();
                        starts.try_reserve_exact(rank).map_err(|_| {
                            Error::ResourceLimit("failed to allocate hyperslab v1 starts".into())
                        })?;
                        for _ in 0..rank {
                            starts.push(u64::from(cursor.read_u32_le()?));
                        }
                        let mut blocks = Vec::new();
                        blocks.try_reserve_exact(rank).map_err(|_| {
                            Error::ResourceLimit("failed to allocate hyperslab v1 blocks".into())
                        })?;
                        for &s in &starts {
                            let e = u64::from(cursor.read_u32_le()?);
                            let len = e.checked_sub(s).and_then(|v| v.checked_add(1)).ok_or_else(
                                || Error::InvalidData("invalid v1 hyperslab bounds".into()),
                            )?;
                            blocks.push(len);
                        }
                        Ok(HyperslabBlock { starts, blocks })
                    };
                if num_blocks == 1 {
                    let block = read_block(cursor)?;
                    return Ok(RegionSelection::Hyperslab {
                        rank,
                        starts: block.starts,
                        strides: vec![1u64; rank],
                        counts: vec![1u64; rank],
                        blocks: block.blocks,
                    });
                }
                let mut parsed_blocks = Vec::new();
                parsed_blocks.try_reserve_exact(num_blocks).map_err(|_| {
                    Error::ResourceLimit("failed to allocate hyperslab v1 blocks list".into())
                })?;
                for _ in 0..num_blocks {
                    parsed_blocks.push(read_block(cursor)?);
                }
                return Ok(RegionSelection::HyperslabBlocks {
                    rank,
                    blocks: parsed_blocks,
                });
            }
            // Regular hyperslab encoding (v3+): flags (u8), coord_width (u8), rank (u32).
            let enc_flags = cursor.read_u8()?;
            let elem_bytes = cursor.read_u8()? as usize;
            let coord_width = match elem_bytes {
                1 | 2 | 4 | 8 => elem_bytes,
                _ => {
                    return Err(Error::InvalidData(format!(
                        "unsupported hyperslab coordinate width {elem_bytes}"
                    )));
                }
            };
            let _ = enc_flags;
            let rank = validate_selection_rank(cursor.read_u32_le()?)?;
            check_selection_bytes_available(
                cursor,
                (rank as u64)
                    .checked_mul(4)
                    .and_then(|n| n.checked_mul(coord_width as u64)),
                "hyperslab selection",
            )?;
            let mut starts = Vec::with_capacity(rank);
            let mut strides = Vec::with_capacity(rank);
            let mut counts = Vec::with_capacity(rank);
            let mut blocks = Vec::with_capacity(rank);
            for _ in 0..rank {
                starts.push(cursor.read_uvar(coord_width)?);
                strides.push(cursor.read_uvar(coord_width)?);
                counts.push(cursor.read_uvar(coord_width)?);
                blocks.push(cursor.read_uvar(coord_width)?);
            }
            Ok(RegionSelection::Hyperslab {
                rank,
                starts,
                strides,
                counts,
                blocks,
            })
        }
        1 => {
            // H5S_SEL_POINTS: version u32, rank u32, num_points u32, coords...
            let sel_version = cursor.read_u32_le()?;
            let rank = validate_selection_rank(cursor.read_u32_le()?)?;
            let num_points = cursor.read_u32_le()? as usize;
            if rank == 0 && num_points > 0 {
                return Err(Error::InvalidData(
                    "point selection with rank 0 cannot contain points".into(),
                ));
            }
            let coord_width = if sel_version >= 2 { 8 } else { 4 };
            let needed = (num_points as u64)
                .checked_mul(rank as u64)
                .and_then(|n| n.checked_mul(coord_width as u64));
            check_selection_bytes_available(cursor, needed, "point selection")?;
            if let Some(limits) = security {
                if num_points > limits.max_vlen_elements {
                    return Err(Error::ResourceLimit(format!(
                        "point selection count {num_points} exceeds max_vlen_elements ({})",
                        limits.max_vlen_elements
                    )));
                }
                let est_bytes = num_points
                    .checked_mul(
                        std::mem::size_of::<Vec<u64>>()
                            .saturating_add(rank.saturating_mul(std::mem::size_of::<u64>())),
                    )
                    .ok_or_else(|| {
                        Error::ResourceLimit("point selection allocation overflows usize".into())
                    })?;
                if est_bytes > limits.max_total_alloc_bytes {
                    return Err(Error::ResourceLimit(format!(
                        "point selection allocation {est_bytes} exceeds max_total_alloc_bytes ({})",
                        limits.max_total_alloc_bytes
                    )));
                }
            }
            let mut points = Vec::new();
            points.try_reserve_exact(num_points).map_err(|_| {
                Error::ResourceLimit("failed to allocate point selection list".into())
            })?;
            for _ in 0..num_points {
                let mut pt = Vec::new();
                pt.try_reserve_exact(rank).map_err(|_| {
                    Error::ResourceLimit("failed to allocate point coordinates".into())
                })?;
                for _ in 0..rank {
                    pt.push(cursor.read_uvar(coord_width)?);
                }
                points.push(pt);
            }
            Ok(RegionSelection::Points { rank, points })
        }
        other => Err(Error::InvalidData(format!(
            "unsupported HDF5 dataspace selection type {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_object_reference_8byte() {
        let addr: u64 = 0x1234_5678_9ABC_DEF0;
        let bytes = addr.to_le_bytes();
        assert_eq!(resolve_object_reference(&bytes, 8).unwrap(), addr);
    }

    #[test]
    fn resolve_object_reference_4byte() {
        let addr: u32 = 0x1234_5678;
        let bytes = addr.to_le_bytes();
        assert_eq!(resolve_object_reference(&bytes, 4).unwrap(), addr as u64);
    }

    #[test]
    fn object_references_read_8_byte_addresses() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1000u64.to_le_bytes());
        data.extend_from_slice(&0x2000u64.to_le_bytes());
        data.extend_from_slice(&0x3000u64.to_le_bytes());
        assert_eq!(
            read_object_references(&data, 8).unwrap(),
            vec![0x1000, 0x2000, 0x3000]
        );
    }

    #[test]
    fn decodes_libhdf5_region_v1_heap_payload() {
        // Captured verbatim from libhdf5 1.14.6 GCOL object 1 for arr[1:3, 1:3].
        let hex = "5f01000000000000020000000300000001020200000001000100010002000100010001000200";
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let decoded = decode_region_heap_payload(&bytes, 8).unwrap();
        assert_eq!(
            decoded,
            DecodedReference::DatasetRegion {
                address: 0x015f,
                selection: RegionSelection::Hyperslab {
                    rank: 2,
                    starts: vec![1, 1],
                    strides: vec![1, 1],
                    counts: vec![1, 1],
                    blocks: vec![2, 2],
                },
            }
        );
    }

    #[test]
    fn decodes_libhdf5_attr_v2_blob() {
        // Captured verbatim from libhdf5 1.14.6 GCOL object 2 for attribute "tag" on /arr.
        let blob = [
            0x08, 0x20, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, b't', b'a', b'g',
        ];
        let decoded = decode_reference_v2_blob(&blob, 4, 8).unwrap();
        assert_eq!(
            decoded,
            DecodedReference::Attribute {
                address: 0x0320,
                name: "tag".to_string(),
            }
        );
    }

    #[test]
    fn decodes_libhdf5_region_v2_blob() {
        // Captured verbatim from libhdf5 1.14.6 GCOL object 1 for arr[1:3, 1:3].
        let hex = concat!(
            "08200300000000000028000000",
            "02000000",
            "02000000010000000000000018000000020000000100000001000000010000000200000002000000"
        );
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let decoded = decode_reference_v2_blob(&bytes, 3, 8).unwrap();
        assert_eq!(
            decoded,
            DecodedReference::DatasetRegion {
                address: 0x0320,
                selection: RegionSelection::Hyperslab {
                    rank: 2,
                    starts: vec![1, 1],
                    strides: vec![1, 1],
                    counts: vec![1, 1],
                    blocks: vec![2, 2],
                },
            }
        );
    }

    #[test]
    fn too_short_reference() {
        let data = [0x01, 0x02];
        assert!(matches!(
            resolve_object_reference(&data, 8).unwrap_err(),
            Error::InvalidData(_)
        ));
    }

    #[test]
    fn selection_parser_rejects_unbounded_rank_and_point_counts() {
        // Hyperslab v1 with rank = u32::MAX.
        let mut v1 = Vec::new();
        for w in [2u32, 1, 0, 0, u32::MAX, 1] {
            v1.extend_from_slice(&w.to_le_bytes());
        }
        assert!(parse_selection_bytes(&mut Cursor::new(&v1)).is_err());

        // Hyperslab v3+ with rank = u32::MAX.
        let mut v3 = Vec::new();
        v3.extend_from_slice(&2u32.to_le_bytes());
        v3.extend_from_slice(&3u32.to_le_bytes());
        v3.push(0); // flags
        v3.push(8); // coord_width
        v3.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_selection_bytes(&mut Cursor::new(&v3)).is_err());

        // Point selection with rank = 2, num_points = u32::MAX.
        let mut pts = Vec::new();
        for w in [1u32, 2, 2, u32::MAX] {
            pts.extend_from_slice(&w.to_le_bytes());
        }
        assert!(parse_selection_bytes(&mut Cursor::new(&pts)).is_err());

        // Point selection with rank = 0, num_points > 0.
        let mut pts_zero_rank = Vec::new();
        for w in [1u32, 2, 0, 16] {
            pts_zero_rank.extend_from_slice(&w.to_le_bytes());
        }
        assert!(parse_selection_bytes(&mut Cursor::new(&pts_zero_rank)).is_err());

        // Valid 2-point selection rejected when SecurityLimits caps point count.
        let mut valid_pts = Vec::new();
        for w in [1u32, 1, 1, 2, 10, 20] {
            valid_pts.extend_from_slice(&w.to_le_bytes());
        }
        let limits = SecurityLimits::untrusted().with_max_vlen_elements(1);
        assert!(matches!(
            parse_selection_bytes_with_limits(&mut Cursor::new(&valid_pts), Some(&limits)),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn decodes_multiblock_v1_hyperslab_selection_and_enforces_limits() {
        let mut raw = Vec::new();
        let rank = 2u32;
        let num_blocks = 2u32;
        let total_len = 8u32 + num_blocks * rank * 8;
        for w in [
            2u32, // H5S_SEL_HYPERSLABS
            1,    // SEL_VERSION_1
            0,    // reserved
            total_len, rank, num_blocks, 1, 1, 2, 2, // block 0: starts=[1,1], ends=[2,2]
            4, 2, 5, 6, // block 1: starts=[4,2], ends=[5,6]
        ] {
            raw.extend_from_slice(&w.to_le_bytes());
        }

        let mut cursor = Cursor::new(&raw);
        let sel = parse_selection_bytes(&mut cursor).unwrap();
        assert_eq!(cursor.remaining(), 0);
        assert_eq!(
            sel,
            RegionSelection::HyperslabBlocks {
                rank: 2,
                blocks: vec![
                    HyperslabBlock {
                        starts: vec![1, 1],
                        blocks: vec![2, 2],
                    },
                    HyperslabBlock {
                        starts: vec![4, 2],
                        blocks: vec![2, 5],
                    },
                ],
            }
        );

        // Also works inside a legacy H5R_DATASET_REGION heap payload.
        let mut heap_payload = 0x0320u64.to_le_bytes().to_vec();
        heap_payload.extend_from_slice(&raw);
        let decoded = decode_region_heap_payload(&heap_payload, 8).unwrap();
        assert_eq!(
            decoded,
            DecodedReference::DatasetRegion {
                address: 0x0320,
                selection: sel,
            }
        );

        // SecurityLimits caps num_blocks.
        let limits = SecurityLimits::untrusted().with_max_vlen_elements(1);
        assert!(matches!(
            parse_selection_bytes_with_limits(&mut Cursor::new(&raw), Some(&limits)),
            Err(Error::ResourceLimit(_))
        ));

        // Truncated num_blocks = u32::MAX fails before allocation.
        let mut bad_count = Vec::new();
        for w in [2u32, 1, 0, 16, 2, u32::MAX] {
            bad_count.extend_from_slice(&w.to_le_bytes());
        }
        assert!(matches!(
            parse_selection_bytes(&mut Cursor::new(&bad_count)),
            Err(Error::UnexpectedEof { .. })
        ));

        // Inverted bounds (end < start) are rejected.
        let mut bad_bounds = Vec::new();
        for w in [2u32, 1, 0, 24, 2, 1, 3, 3, 1, 1] {
            bad_bounds.extend_from_slice(&w.to_le_bytes());
        }
        assert!(matches!(
            parse_selection_bytes(&mut Cursor::new(&bad_bounds)),
            Err(Error::InvalidData(_))
        ));
    }
}
