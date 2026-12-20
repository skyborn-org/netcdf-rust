//! HDF5 File Space Info message (type `0x0017`, `H5O_FSINFO_ID`).
//!
//! Appears inside the superblock extension object header and declares the
//! file-space allocation strategy (`FSM_AGGR`, `PAGE`, `AGGR`, `NONE`),
//! persistence flag, free-space threshold, and page size.

use crate::error::{Error, Result};
use crate::io::Cursor;

/// File-space management strategy declared in `MSG_FILE_SPACE_INFO`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileSpaceStrategy {
    /// Free-space managers, aggregators, and virtual file driver (`H5F_FSPACE_STRATEGY_FSM_AGGR`).
    FsmAggr,
    /// Paged aggregation (`H5F_FSPACE_STRATEGY_PAGE`).
    Page,
    /// Aggregators and virtual file driver (`H5F_FSPACE_STRATEGY_AGGR`).
    Aggr,
    /// Virtual file driver only (`H5F_FSPACE_STRATEGY_NONE`).
    None,
}

impl FileSpaceStrategy {
    fn from_code(code: u8) -> Result<Self> {
        match code {
            0 => Ok(Self::FsmAggr),
            1 => Ok(Self::Page),
            2 => Ok(Self::Aggr),
            3 => Ok(Self::None),
            other => Err(Error::InvalidData(format!(
                "unsupported HDF5 file space strategy code {other}"
            ))),
        }
    }
}

/// Parsed HDF5 File Space Info message (`MSG_FILE_SPACE_INFO`, `0x0017`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSpaceInfoMessage {
    pub version: u8,
    pub strategy: FileSpaceStrategy,
    pub persist: bool,
    pub threshold: u64,
    pub page_size: u64,
    pub page_end_meta_threshold: u16,
    pub eoa_pre_fsm: u64,
    pub free_space_manager_addresses: [u64; 6],
}

impl FileSpaceInfoMessage {
    /// Return the page size in bytes when this file uses `H5F_FSPACE_STRATEGY_PAGE`.
    pub fn effective_page_size(&self) -> Option<u64> {
        (self.strategy == FileSpaceStrategy::Page && self.page_size > 0).then_some(self.page_size)
    }
}

/// Parse a `MSG_FILE_SPACE_INFO` payload (version 0 or version 1).
pub fn parse(
    cursor: &mut Cursor<'_>,
    offset_size: u8,
    length_size: u8,
    msg_size: usize,
) -> Result<FileSpaceInfoMessage> {
    let start = cursor.position();
    let version = cursor.read_u8()?;
    let msg = match version {
        0 => {
            let strategy = FileSpaceStrategy::from_code(cursor.read_u8()?)?;
            let persist = cursor.read_u8()? != 0;
            let threshold = cursor.read_length(length_size)?;
            let mut addrs = [u64::MAX; 6];
            if persist {
                for slot in &mut addrs {
                    *slot = cursor.read_offset(offset_size)?;
                }
            }
            FileSpaceInfoMessage {
                version,
                strategy,
                persist,
                threshold,
                page_size: 0,
                page_end_meta_threshold: 0,
                eoa_pre_fsm: u64::MAX,
                free_space_manager_addresses: addrs,
            }
        }
        1 => {
            let strategy = FileSpaceStrategy::from_code(cursor.read_u8()?)?;
            let persist = cursor.read_u8()? != 0;
            let threshold = cursor.read_length(length_size)?;
            let page_size = cursor.read_length(length_size)?;
            let page_end_meta_threshold = cursor.read_u16_le()?;
            let eoa_pre_fsm = cursor.read_offset(offset_size)?;
            let mut addrs = [u64::MAX; 6];
            if persist {
                for slot in &mut addrs {
                    *slot = cursor.read_offset(offset_size)?;
                }
            }
            FileSpaceInfoMessage {
                version,
                strategy,
                persist,
                threshold,
                page_size,
                page_end_meta_threshold,
                eoa_pre_fsm,
                free_space_manager_addresses: addrs,
            }
        }
        other => {
            return Err(Error::InvalidData(format!(
                "unsupported HDF5 FileSpaceInfo message version {other}"
            )));
        }
    };

    let consumed = usize::try_from(cursor.position().saturating_sub(start))
        .map_err(|_| Error::InvalidData("FileSpaceInfo message length overflow".into()))?;
    if consumed > msg_size {
        return Err(Error::InvalidData(format!(
            "FileSpaceInfo message payload ({consumed} bytes) exceeds declared message size ({msg_size} bytes)"
        )));
    }
    if consumed < msg_size {
        cursor.skip(msg_size - consumed)?;
    }
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hdf5_114_paged_file_space_info_bytes() {
        // Captured from HDF5 1.14.6 H5Pset_file_space_strategy(PAGE, 0, 1), page_size=65536.
        let raw = [
            0x01, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff,
        ];
        let mut cursor = Cursor::new(&raw);
        let msg = parse(&mut cursor, 8, 8, raw.len()).unwrap();
        assert_eq!(msg.version, 1);
        assert_eq!(msg.strategy, FileSpaceStrategy::Page);
        assert!(!msg.persist);
        assert_eq!(msg.threshold, 1);
        assert_eq!(msg.page_size, 65536);
        assert_eq!(msg.effective_page_size(), Some(65536));
        assert_eq!(msg.page_end_meta_threshold, 0);
        assert_eq!(msg.eoa_pre_fsm, u64::MAX);

        let mut truncated = Cursor::new(&raw);
        assert!(parse(&mut truncated, 8, 8, raw.len() - 1).is_err());
    }
}
