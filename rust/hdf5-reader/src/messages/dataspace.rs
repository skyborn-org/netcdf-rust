//! HDF5 Dataspace message (type 0x0001).
//!
//! A dataspace describes the shape of a dataset: scalar, null, or simple
//! (one or more dimensions with current and optional maximum sizes).

use crate::error::{Error, Result};
use crate::io::Cursor;
pub use hdf5_core::{DataspaceMessage, DataspaceType, UNLIMITED};

/// Parse a dataspace message.
///
/// `length_size` is needed for version 1 where dimensions are stored using
/// the file-global length size.
pub fn parse(
    cursor: &mut Cursor<'_>,
    _offset_size: u8,
    length_size: u8,
    msg_size: usize,
) -> Result<DataspaceMessage> {
    let start = cursor.position();
    let version = cursor.read_u8()?;

    match version {
        1 => parse_v1(cursor, length_size),
        2 => parse_v2(cursor, length_size),
        v => Err(Error::UnsupportedDataspaceVersion(v)),
    }
    .and_then(|msg| {
        super::finish_message(cursor, start, msg_size, "dataspace")?;
        Ok(msg)
    })
}

fn read_max_dims(cursor: &mut Cursor<'_>, rank: u8, length_size: u8) -> Result<Vec<u64>> {
    let mut md = Vec::with_capacity(rank as usize);
    for _ in 0..rank {
        let val = cursor.read_length(length_size)?;
        md.push(if Cursor::is_undefined_offset(val, length_size) {
            UNLIMITED
        } else {
            val
        });
    }
    Ok(md)
}

/// Version 1 dataspace message.
fn parse_v1(cursor: &mut Cursor<'_>, length_size: u8) -> Result<DataspaceMessage> {
    let rank = cursor.read_u8()?;
    let flags = cursor.read_u8()?;
    let _reserved = cursor.read_u8()?; // reserved
    let _reserved2 = cursor.read_u32_le()?; // reserved

    let has_max_dims = (flags & 0x01) != 0;
    // Bit 1 was "permutation index present" in v1 but is never actually set
    // in practice. We skip it if the flag is set.
    let has_permutation = (flags & 0x02) != 0;

    let dataspace_type = if rank == 0 {
        DataspaceType::Scalar
    } else {
        DataspaceType::Simple
    };

    let mut dims = Vec::with_capacity(rank as usize);
    for _ in 0..rank {
        dims.push(cursor.read_length(length_size)?);
    }

    let max_dims = if has_max_dims {
        Some(read_max_dims(cursor, rank, length_size)?)
    } else {
        None
    };
    validate_dims_within_max(&dims, max_dims.as_deref())?;

    if has_permutation {
        // Skip permutation indices — each is `length_size` bytes.
        for _ in 0..rank {
            cursor.read_length(length_size)?;
        }
    }

    Ok(DataspaceMessage {
        rank,
        dims,
        max_dims,
        dataspace_type,
    })
}

/// Reject dataspaces whose current extent exceeds a finite declared maximum.
fn validate_dims_within_max(dims: &[u64], max_dims: Option<&[u64]>) -> Result<()> {
    let Some(max_dims) = max_dims else {
        return Ok(());
    };
    for (axis, (cur, max)) in dims.iter().zip(max_dims.iter()).enumerate() {
        if *max != UNLIMITED && cur > max {
            return Err(Error::InvalidData(format!(
                "dataspace dimension {axis} current size {cur} exceeds maximum size {max}"
            )));
        }
    }
    Ok(())
}

/// Version 2 dataspace message.
fn parse_v2(cursor: &mut Cursor<'_>, length_size: u8) -> Result<DataspaceMessage> {
    let rank = cursor.read_u8()?;
    let flags = cursor.read_u8()?;
    let ds_type_byte = cursor.read_u8()?;

    let has_max_dims = (flags & 0x01) != 0;

    let dataspace_type = match ds_type_byte {
        0 => DataspaceType::Scalar,
        1 => DataspaceType::Simple,
        2 => DataspaceType::Null,
        _ => {
            return Err(Error::InvalidData(format!(
                "unknown dataspace type: {}",
                ds_type_byte
            )))
        }
    };

    let mut dims = Vec::with_capacity(rank as usize);
    for _ in 0..rank {
        dims.push(cursor.read_length(length_size)?);
    }

    let max_dims = if has_max_dims {
        Some(read_max_dims(cursor, rank, length_size)?)
    } else {
        None
    };
    validate_dims_within_max(&dims, max_dims.as_deref())?;

    Ok(DataspaceMessage {
        rank,
        dims,
        max_dims,
        dataspace_type,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_v1_scalar() {
        // Version 1, rank=0 (scalar), flags=0, reserved bytes
        let data = [
            0x01, // version
            0x00, // rank
            0x00, // flags
            0x00, // reserved
            0x00, 0x00, 0x00, 0x00, // reserved u32
        ];
        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.rank, 0);
        assert_eq!(msg.dataspace_type, DataspaceType::Scalar);
        assert!(msg.dims.is_empty());
        assert!(msg.max_dims.is_none());
        assert_eq!(msg.num_elements().unwrap(), 1);
    }

    #[test]
    fn parse_v1_simple_2d() {
        // Version 1, rank=2, flags=0x01 (has max dims), 8-byte lengths
        let mut data = vec![
            0x01, // version
            0x02, // rank
            0x01, // flags (has max dims)
            0x00, // reserved
            0x00, 0x00, 0x00, 0x00, // reserved u32
        ];
        // dim[0] = 10
        data.extend_from_slice(&10u64.to_le_bytes());
        // dim[1] = 20
        data.extend_from_slice(&20u64.to_le_bytes());
        // max_dim[0] = 100
        data.extend_from_slice(&100u64.to_le_bytes());
        // max_dim[1] = UNLIMITED
        data.extend_from_slice(&u64::MAX.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.rank, 2);
        assert_eq!(msg.dims, vec![10, 20]);
        assert_eq!(msg.max_dims.as_ref().unwrap(), &vec![100, UNLIMITED]);
        assert_eq!(msg.dataspace_type, DataspaceType::Simple);
        assert_eq!(msg.num_elements().unwrap(), 200);
    }

    #[test]
    fn parse_v2_simple_1d() {
        // Version 2, rank=1, flags=0x00, type=1 (simple), 4-byte lengths
        let mut data = vec![
            0x02, // version
            0x01, // rank
            0x00, // flags
            0x01, // type = simple
        ];
        // dim[0] = 42
        data.extend_from_slice(&42u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 4, 4, data.len()).unwrap();
        assert_eq!(msg.rank, 1);
        assert_eq!(msg.dims, vec![42]);
        assert!(msg.max_dims.is_none());
        assert_eq!(msg.dataspace_type, DataspaceType::Simple);
    }

    #[test]
    fn parse_v2_null() {
        let data = [
            0x02, // version
            0x00, // rank
            0x00, // flags
            0x02, // type = null
        ];
        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.dataspace_type, DataspaceType::Null);
        assert_eq!(msg.num_elements().unwrap(), 0);
    }

    #[test]
    fn parse_v2_with_max_dims() {
        let mut data = vec![
            0x02, // version
            0x03, // rank = 3
            0x01, // flags = has max dims
            0x01, // type = simple
        ];
        // current dims: 5, 10, 15
        for &d in &[5u64, 10, 15] {
            data.extend_from_slice(&d.to_le_bytes());
        }
        // max dims: 50, 100, UNLIMITED
        for &d in &[50u64, 100, u64::MAX] {
            data.extend_from_slice(&d.to_le_bytes());
        }

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.rank, 3);
        assert_eq!(msg.dims, vec![5, 10, 15]);
        let md = msg.max_dims.clone().unwrap();
        assert_eq!(md, vec![50, 100, UNLIMITED]);
        assert_eq!(msg.num_elements().unwrap(), 750);
    }

    #[test]
    fn unsupported_version() {
        let data = [0x03, 0x00, 0x00, 0x00];
        let mut cursor = Cursor::new(&data);
        assert!(parse(&mut cursor, 8, 8, data.len()).is_err());
    }

    #[test]
    fn num_elements_rejects_overflow() {
        let msg = DataspaceMessage {
            rank: 2,
            dims: vec![u64::MAX, 2],
            max_dims: None,
            dataspace_type: DataspaceType::Simple,
        };

        let err = msg.num_elements().unwrap_err();
        assert!(err.to_string().contains("element count"));
    }

    fn v2_with_max(cur: u64, max: u64) -> Vec<u8> {
        let mut data = vec![0x02, 0x01, 0x01, 0x01];
        data.extend_from_slice(&cur.to_le_bytes());
        data.extend_from_slice(&max.to_le_bytes());
        data
    }

    #[test]
    fn reject_current_dim_exceeding_max() {
        let data = v2_with_max(11, 10);
        let mut cursor = Cursor::new(&data);
        let err = parse(&mut cursor, 8, 8, data.len()).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn accept_current_dim_within_or_unlimited_max() {
        for (cur, max) in [(10, 10), (3, 10), (u64::MAX - 1, UNLIMITED)] {
            let data = v2_with_max(cur, max);
            let mut cursor = Cursor::new(&data);
            assert!(parse(&mut cursor, 8, 8, data.len()).is_ok());
        }
    }

    #[test]
    fn normalize_unlimited_sentinel_across_all_length_sizes() {
        for length_size in [2u8, 4, 8] {
            let write_len = |buf: &mut Vec<u8>, val: u64| match length_size {
                2 => buf.extend_from_slice(&(val as u16).to_le_bytes()),
                4 => buf.extend_from_slice(&(val as u32).to_le_bytes()),
                8 => buf.extend_from_slice(&val.to_le_bytes()),
                _ => unreachable!(),
            };
            let sentinel = match length_size {
                2 => 0xFFFFu64,
                4 => 0xFFFF_FFFFu64,
                8 => u64::MAX,
                _ => unreachable!(),
            };

            // v1 dataspace: rank=2, has max_dims, dims=[4, 6], max_dims=[4, UNLIMITED]
            let mut v1 = vec![0x01, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00];
            write_len(&mut v1, 4);
            write_len(&mut v1, 6);
            write_len(&mut v1, 4);
            write_len(&mut v1, sentinel);
            let mut cur1 = Cursor::new(&v1);
            let msg1 = parse(&mut cur1, length_size, length_size, v1.len()).unwrap();
            assert_eq!(msg1.dims, vec![4, 6]);
            assert_eq!(msg1.max_dims.as_deref(), Some(&[4, UNLIMITED][..]));

            // v2 dataspace: rank=2, has max_dims, type=Simple, dims=[4, 6], max_dims=[4, UNLIMITED]
            let mut v2 = vec![0x02, 0x02, 0x01, 0x01];
            write_len(&mut v2, 4);
            write_len(&mut v2, 6);
            write_len(&mut v2, 4);
            write_len(&mut v2, sentinel);
            let mut cur2 = Cursor::new(&v2);
            let msg2 = parse(&mut cur2, length_size, length_size, v2.len()).unwrap();
            assert_eq!(msg2.dims, vec![4, 6]);
            assert_eq!(msg2.max_dims.as_deref(), Some(&[4, UNLIMITED][..]));
        }
    }
}
