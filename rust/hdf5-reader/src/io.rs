#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )
)]
use std::collections::BTreeMap;

use crate::error::{ByteOrder, Error, Result};
use crate::storage::{Storage, StorageBuffer};

/// Maximum byte budget allocated per `read_ranges_into` batch in metadata
/// index traversal.
pub(crate) const MAX_METADATA_BATCH_BYTES: usize = 4 * 1024 * 1024;

pub(crate) enum MetadataBatchBytes {
    Single(StorageBuffer),
    Multi {
        buf: Vec<u8>,
        spans: Vec<(usize, usize)>,
    },
}

impl MetadataBatchBytes {
    pub(crate) fn slice(&self, index: usize) -> Option<&[u8]> {
        match self {
            Self::Single(buf) => (index == 0).then_some(buf.as_ref()),
            Self::Multi { buf, spans } => {
                let &(start, end) = spans.get(index)?;
                buf.get(start..end)
            }
        }
    }
}

pub(crate) fn read_metadata_range_batch(
    storage: &dyn Storage,
    ranges: &[(u64, usize)],
    context: &str,
) -> Result<MetadataBatchBytes> {
    for &(_, len) in ranges {
        check_metadata_read_len(len, crate::DEFAULT_MAX_OBJECT_HEADER_BYTES, None, context)?;
    }

    if let &[(offset, len)] = ranges {
        return Ok(MetadataBatchBytes::Single(storage.read_range(offset, len)?));
    }

    let mut total_bytes = 0usize;
    let mut spans = Vec::with_capacity(ranges.len());
    for &(_, len) in ranges {
        let end = total_bytes.checked_add(len).ok_or_else(|| {
            Error::InvalidData(format!("{context} exceeds platform usize capacity"))
        })?;
        spans.push((total_bytes, end));
        total_bytes = end;
    }

    let mut buf = vec![0u8; total_bytes];
    {
        let mut ops = Vec::with_capacity(ranges.len());
        let mut rest = buf.as_mut_slice();
        for &(offset, len) in ranges {
            let (head, tail) = rest.split_at_mut_checked(len).ok_or_else(|| {
                Error::InvalidData(format!("{context} batch split out of bounds"))
            })?;
            ops.push((offset, head));
            rest = tail;
        }
        storage.read_ranges_into(&mut ops)?;
    }

    Ok(MetadataBatchBytes::Multi { buf, spans })
}

/// Partition `ranges` into bounded-memory windows of at most `max_batch_bytes`
/// (each window contains at least one range) and invoke `on_window(start, end, batch)`.
pub(crate) fn for_each_metadata_batch_window<F>(
    storage: &dyn Storage,
    ranges: &[(u64, usize)],
    max_batch_bytes: usize,
    context: &str,
    mut on_window: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &MetadataBatchBytes) -> Result<()>,
{
    for &(_, len) in ranges {
        check_metadata_read_len(len, crate::DEFAULT_MAX_OBJECT_HEADER_BYTES, None, context)?;
    }

    let mut start = 0usize;
    while start < ranges.len() {
        let mut end = start;
        let mut batch_bytes = 0usize;
        while let Some(&(_, len)) = ranges.get(end) {
            if end > start && batch_bytes.saturating_add(len) > max_batch_bytes {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(len);
            end = end.saturating_add(1);
        }
        let window = ranges
            .get(start..end)
            .ok_or_else(|| Error::InvalidData(format!("{context} batch window out of bounds")))?;
        let batch = read_metadata_range_batch(storage, window, context)?;
        on_window(start, end, &batch)?;
        start = end;
    }
    Ok(())
}

/// Reject metadata reads exceeding `default_cap` or an explicit `SecurityLimits` allocation cap.
pub(crate) fn check_metadata_read_len(
    len: usize,
    default_cap: usize,
    security: Option<(&hdf5_core::SecurityLimits, &hdf5_core::SecurityState)>,
    label: &str,
) -> Result<()> {
    let cap = match security {
        Some((limits, _)) => default_cap.min(limits.max_total_alloc_bytes),
        None => default_cap,
    };
    if len > cap {
        return Err(Error::ResourceLimit(format!(
            "{label} ({len} bytes) exceeds metadata read limit ({cap})"
        )));
    }
    Ok(())
}

/// Record `[start, start + len)` and reject any overlap or exact revisit.
pub(crate) fn record_non_overlapping_range(
    ranges: &mut BTreeMap<u64, u64>,
    start: u64,
    len: u64,
    context: &str,
) -> Result<()> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::InvalidData(format!("{context} range overflows at {start:#x}")))?;
    if let Some((&prev_start, &prev_end)) = ranges.range(..=start).next_back() {
        if prev_start == start {
            return Err(Error::InvalidData(format!(
                "{context} revisits node at offset {start:#x}"
            )));
        }
        if prev_end > start {
            return Err(Error::InvalidData(format!(
                "{context} has overlapping nodes at offsets {prev_start:#x}..{prev_end:#x} and {start:#x}..{end:#x}"
            )));
        }
    }
    if let Some((&next_start, &next_end)) = ranges.range(start..).next() {
        if end > next_start {
            return Err(Error::InvalidData(format!(
                "{context} has overlapping nodes at offsets {start:#x}..{end:#x} and {next_start:#x}..{next_end:#x}"
            )));
        }
    }
    ranges.insert(start, end);
    Ok(())
}

/// Convert a file offset/length to `usize`, failing instead of truncating.
#[inline]
pub(crate) fn u64_to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::OffsetOutOfBounds(value))
}

/// Convert an in-memory size to `u64` (infallible on supported targets).
#[inline]
pub(crate) fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// A cursor over a byte slice for sequential reading with endian-aware helpers.
///
/// All HDF5 file parsing goes through this type. It wraps a `&[u8]` and tracks
/// the current position. Methods advance the position on success.
#[derive(Clone)]
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Create a new cursor at position 0.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Current byte position.
    #[inline]
    pub fn position(&self) -> u64 {
        usize_to_u64(self.pos)
    }

    /// Set the position.
    pub fn set_position(&mut self, pos: u64) {
        self.pos = usize::try_from(pos).unwrap_or(usize::MAX);
    }

    /// Total length of the underlying data.
    #[inline]
    pub fn len(&self) -> u64 {
        usize_to_u64(self.data.len())
    }

    /// Returns `true` if the underlying data is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Remaining bytes from current position.
    #[inline]
    pub fn remaining(&self) -> u64 {
        usize_to_u64(self.data.len().saturating_sub(self.pos))
    }

    /// Get the underlying data slice.
    #[inline]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Get a slice starting from an absolute offset.
    pub fn slice_from(&self, offset: u64) -> Result<&'a [u8]> {
        let start = u64_to_usize(offset)?;
        self.data
            .get(start..)
            .ok_or(Error::OffsetOutOfBounds(offset))
    }

    /// Create a new cursor at a given absolute offset.
    pub fn at_offset(&self, offset: u64) -> Result<Cursor<'a>> {
        let pos = u64_to_usize(offset)?;
        if pos > self.data.len() {
            return Err(Error::OffsetOutOfBounds(offset));
        }
        Ok(Cursor {
            data: self.data,
            pos,
        })
    }

    /// Read exactly `n` bytes and advance.
    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(Error::UnexpectedEof {
            offset: usize_to_u64(self.pos),
            needed: usize_to_u64(n),
            available: self.remaining(),
        })?;
        if end > self.data.len() {
            return Err(Error::UnexpectedEof {
                offset: usize_to_u64(self.pos),
                needed: usize_to_u64(n),
                available: self.remaining(),
            });
        }
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(Error::OffsetOutOfBounds(usize_to_u64(end)))?;
        self.pos = end;
        Ok(slice)
    }

    /// Peek at the next `n` bytes without advancing.
    pub fn peek_bytes(&self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(Error::UnexpectedEof {
            offset: usize_to_u64(self.pos),
            needed: usize_to_u64(n),
            available: self.remaining(),
        })?;
        if end > self.data.len() {
            return Err(Error::UnexpectedEof {
                offset: usize_to_u64(self.pos),
                needed: usize_to_u64(n),
                available: self.remaining(),
            });
        }
        self.data
            .get(self.pos..end)
            .ok_or(Error::OffsetOutOfBounds(usize_to_u64(end)))
    }

    /// Skip `n` bytes.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        let end = self.pos.checked_add(n).ok_or(Error::UnexpectedEof {
            offset: usize_to_u64(self.pos),
            needed: usize_to_u64(n),
            available: self.remaining(),
        })?;
        if end > self.data.len() {
            return Err(Error::UnexpectedEof {
                offset: usize_to_u64(self.pos),
                needed: usize_to_u64(n),
                available: self.remaining(),
            });
        }
        self.pos = end;
        Ok(())
    }

    /// Align position to `alignment` boundary.
    pub fn align(&mut self, alignment: usize) -> Result<()> {
        if alignment == 0 || alignment == 1 {
            return Ok(());
        }
        let remainder = self.pos.checked_rem(alignment).unwrap_or(0);
        if remainder != 0 {
            self.skip(alignment.saturating_sub(remainder))?;
        }
        Ok(())
    }

    // ---- Single-byte reads ----

    /// Read exactly `N` bytes into an array.
    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let b = self.read_bytes(N)?;
        <[u8; N]>::try_from(b).map_err(|_| Error::UnexpectedEof {
            offset: self.position(),
            needed: usize_to_u64(N),
            available: usize_to_u64(b.len()),
        })
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        let [b] = self.read_array::<1>()?;
        Ok(b)
    }

    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(i8::from_le_bytes([self.read_u8()?]))
    }

    // ---- Little-endian reads (HDF5 default) ----

    pub fn read_u16_le(&mut self) -> Result<u16> {
        let b = self.read_array::<2>()?;
        Ok(u16::from_le_bytes(b))
    }

    pub fn read_u32_le(&mut self) -> Result<u32> {
        let b = self.read_array::<4>()?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn read_u64_le(&mut self) -> Result<u64> {
        let b = self.read_array::<8>()?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn read_i16_le(&mut self) -> Result<i16> {
        let b = self.read_array::<2>()?;
        Ok(i16::from_le_bytes(b))
    }

    pub fn read_i32_le(&mut self) -> Result<i32> {
        let b = self.read_array::<4>()?;
        Ok(i32::from_le_bytes(b))
    }

    pub fn read_i64_le(&mut self) -> Result<i64> {
        let b = self.read_array::<8>()?;
        Ok(i64::from_le_bytes(b))
    }

    pub fn read_f32_le(&mut self) -> Result<f32> {
        let b = self.read_array::<4>()?;
        Ok(f32::from_le_bytes(b))
    }

    pub fn read_f64_le(&mut self) -> Result<f64> {
        let b = self.read_array::<8>()?;
        Ok(f64::from_le_bytes(b))
    }

    // ---- Big-endian reads ----

    pub fn read_u16_be(&mut self) -> Result<u16> {
        let b = self.read_array::<2>()?;
        Ok(u16::from_be_bytes(b))
    }

    pub fn read_u32_be(&mut self) -> Result<u32> {
        let b = self.read_array::<4>()?;
        Ok(u32::from_be_bytes(b))
    }

    pub fn read_u64_be(&mut self) -> Result<u64> {
        let b = self.read_array::<8>()?;
        Ok(u64::from_be_bytes(b))
    }

    // ---- Endian-dispatched reads ----

    pub fn read_u16(&mut self, order: ByteOrder) -> Result<u16> {
        match order {
            ByteOrder::LittleEndian => self.read_u16_le(),
            ByteOrder::BigEndian => self.read_u16_be(),
        }
    }

    pub fn read_u32(&mut self, order: ByteOrder) -> Result<u32> {
        match order {
            ByteOrder::LittleEndian => self.read_u32_le(),
            ByteOrder::BigEndian => self.read_u32_be(),
        }
    }

    pub fn read_u64(&mut self, order: ByteOrder) -> Result<u64> {
        match order {
            ByteOrder::LittleEndian => self.read_u64_le(),
            ByteOrder::BigEndian => self.read_u64_be(),
        }
    }

    // ---- Variable-size offset/length reads ----

    /// Read an offset (address) of `size` bytes (little-endian).
    /// HDF5 uses 2/4/8-byte offsets depending on superblock configuration.
    pub fn read_offset(&mut self, size: u8) -> Result<u64> {
        match size {
            2 => self.read_u16_le().map(u64::from),
            4 => self.read_u32_le().map(u64::from),
            8 => self.read_u64_le(),
            _ => Err(Error::UnsupportedOffsetSize(size)),
        }
    }

    /// Read a length of `size` bytes (little-endian).
    pub fn read_length(&mut self, size: u8) -> Result<u64> {
        match size {
            2 => self.read_u16_le().map(u64::from),
            4 => self.read_u32_le().map(u64::from),
            8 => self.read_u64_le(),
            _ => Err(Error::UnsupportedLengthSize(size)),
        }
    }

    /// Read a variable-size unsigned integer of 1..=8 bytes (little-endian).
    pub fn read_uvar(&mut self, size: usize) -> Result<u64> {
        match size {
            1 => self.read_u8().map(u64::from),
            2 => self.read_u16_le().map(u64::from),
            4 => self.read_u32_le().map(u64::from),
            8 => self.read_u64_le(),
            3 | 5..=7 => {
                let bytes = self.read_bytes(size)?;
                let mut value = 0u64;
                for (shift, byte) in bytes.iter().enumerate() {
                    let shift_bits = u32::try_from(shift.saturating_mul(8)).unwrap_or(0);
                    value |= u64::from(*byte).checked_shl(shift_bits).unwrap_or(0);
                }
                Ok(value)
            }
            _ => Err(Error::InvalidData(format!(
                "unsupported variable integer size: {}",
                size
            ))),
        }
    }

    /// Check if an offset value represents the "undefined" address.
    pub fn is_undefined_offset(val: u64, offset_size: u8) -> bool {
        match offset_size {
            2 => val == 0xFFFF,
            4 => val == 0xFFFF_FFFF,
            8 => val == 0xFFFF_FFFF_FFFF_FFFF,
            _ => false,
        }
    }

    /// Read a null-terminated UTF-8 string.
    pub fn read_null_terminated_string(&mut self) -> Result<String> {
        let start = self.pos;
        let tail = self.data.get(start..).unwrap_or(&[]);
        if let Some(len) = tail.iter().position(|&b| b == 0) {
            let s = std::str::from_utf8(tail.get(..len).unwrap_or(&[]))
                .map_err(|e| Error::InvalidData(format!("invalid UTF-8 string: {e}")))?;
            // Skip the string and its null terminator.
            self.pos = start.saturating_add(len).saturating_add(1);
            return Ok(s.to_string());
        }
        self.pos = self.data.len();
        Err(Error::UnexpectedEof {
            offset: usize_to_u64(start),
            needed: 1,
            available: 0,
        })
    }

    /// Read a fixed-length string, trimming null padding.
    pub fn read_fixed_string(&mut self, len: usize) -> Result<String> {
        let bytes = self.read_bytes(len)?;
        // Trim trailing nulls
        let end = bytes
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i.saturating_add(1));
        let s = std::str::from_utf8(bytes.get(..end).unwrap_or(&[]))
            .map_err(|e| Error::InvalidData(format!("invalid UTF-8 string: {e}")))?;
        Ok(s.to_string())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct SpyStorage {
        inner: crate::storage::BytesStorage,
        rtt: std::time::Duration,
        pub(crate) read_range_calls: std::sync::Mutex<usize>,
        pub(crate) read_range_into_calls: std::sync::Mutex<usize>,
        pub(crate) read_ranges_into_sizes: std::sync::Mutex<Vec<usize>>,
    }

    impl SpyStorage {
        pub(crate) fn new(data: Vec<u8>) -> Self {
            Self::with_rtt(data, std::time::Duration::ZERO)
        }

        pub(crate) fn with_rtt(data: Vec<u8>, rtt: std::time::Duration) -> Self {
            Self {
                inner: crate::storage::BytesStorage::new(data),
                rtt,
                read_range_calls: std::sync::Mutex::new(0),
                read_range_into_calls: std::sync::Mutex::new(0),
                read_ranges_into_sizes: std::sync::Mutex::new(Vec::new()),
            }
        }

        pub(crate) fn total_round_trips(&self) -> usize {
            *self.read_range_calls.lock().unwrap()
                + *self.read_range_into_calls.lock().unwrap()
                + self.read_ranges_into_sizes.lock().unwrap().len()
        }
    }

    impl Storage for SpyStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn supports_speculative_peek(&self) -> bool {
            true
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            *self.read_range_calls.lock().unwrap() += 1;
            self.inner.read_range(offset, len)
        }

        fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            *self.read_range_into_calls.lock().unwrap() += 1;
            self.inner.read_range_into(offset, dst)
        }

        fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            self.read_ranges_into_sizes.lock().unwrap().push(ops.len());
            self.inner.read_ranges_into(ops)
        }
    }

    #[test]
    fn cursor_reads_u8_and_advances() {
        let data = [0x42];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_u8().unwrap(), 0x42);
        assert_eq!(c.position(), 1);
    }

    #[test]
    fn cursor_reads_little_endian_u16() {
        let data = [0x01, 0x02];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_u16_le().unwrap(), 0x0201);
    }

    #[test]
    fn cursor_reads_little_endian_u32() {
        let data = [0x01, 0x02, 0x03, 0x04];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_u32_le().unwrap(), 0x04030201);
    }

    #[test]
    fn cursor_reads_little_endian_u64() {
        let data = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_u64_le().unwrap(), 0x0807060504030201);
    }

    #[test]
    fn cursor_reads_offsets_by_width() {
        // 4-byte offset
        let data = [0x00, 0x01, 0x00, 0x00];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_offset(4).unwrap(), 256);

        // 8-byte offset
        let data = [0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00];
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_offset(8).unwrap(), 0x100000000);
    }

    #[test]
    fn null_terminated_string() {
        let data = b"hello\0world";
        let mut c = Cursor::new(data);
        assert_eq!(c.read_null_terminated_string().unwrap(), "hello");
        assert_eq!(c.position(), 6);
    }

    #[test]
    fn fixed_string() {
        let data = b"hi\0\0\0";
        let mut c = Cursor::new(data);
        assert_eq!(c.read_fixed_string(5).unwrap(), "hi");
    }

    #[test]
    fn cursor_aligns_to_requested_boundary() {
        let data = [0u8; 16];
        let mut c = Cursor::new(&data);
        c.skip(3).unwrap();
        c.align(8).unwrap();
        assert_eq!(c.position(), 8);

        // Already aligned
        c.align(8).unwrap();
        assert_eq!(c.position(), 8);
    }

    #[test]
    fn eof_error() {
        let data = [0u8; 2];
        let mut c = Cursor::new(&data);
        assert!(c.read_u32_le().is_err());
    }

    #[test]
    fn undefined_offsets_match_offset_width() {
        assert!(Cursor::is_undefined_offset(0xFFFFFFFF, 4));
        assert!(Cursor::is_undefined_offset(0xFFFFFFFFFFFFFFFF, 8));
        assert!(!Cursor::is_undefined_offset(0, 4));
    }

    #[test]
    fn non_overlapping_range_rejects_revisit_and_overlap() {
        let mut ranges = BTreeMap::new();
        record_non_overlapping_range(&mut ranges, 100, 50, "tree").unwrap();
        record_non_overlapping_range(&mut ranges, 150, 20, "tree").unwrap();
        record_non_overlapping_range(&mut ranges, 50, 50, "tree").unwrap();
        assert!(record_non_overlapping_range(&mut ranges, 100, 10, "tree")
            .unwrap_err()
            .to_string()
            .contains("revisits node"));
        assert!(record_non_overlapping_range(&mut ranges, 140, 20, "tree")
            .unwrap_err()
            .to_string()
            .contains("overlapping"));
        assert!(record_non_overlapping_range(&mut ranges, 160, 20, "tree")
            .unwrap_err()
            .to_string()
            .contains("overlapping"));
    }
}
