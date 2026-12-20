use crate::error::{Error, Result};

/// Compute the legacy HDF5 `< 1.6.3` little-endian Fletcher-32 checksum variant.
///
/// Matches `H5Z__filter_fletcher32` in `HDFGroup/hdf5` (`src/H5Zfletcher32.c`):
/// swaps the two bytes inside each 16-bit halfword of the 32-bit checksum.
#[inline]
pub fn legacy_swap_checksum(checksum: u32) -> u32 {
    ((checksum & 0x00FF_00FF) << 8) | ((checksum & 0xFF00_FF00) >> 8)
}

/// Verify Fletcher-32 checksum and return the payload slice without copying.
///
/// The checksum is stored as the last 4 bytes of the chunk data.
pub fn verify_and_strip_slice(data: &[u8]) -> Result<&[u8]> {
    verify_and_strip_slice_with_fallback(data, false)
}

/// Verify Fletcher-32 checksum with optional legacy HDF5 `< 1.6.3` fallback.
///
/// When `legacy_fallback` is `false`, only the standard HDF5 `>= 1.6.3`
/// checksum is accepted. When `true`, the byte-swapped halfword variant
/// produced by HDF5 `< 1.6.3` on little-endian hosts is also accepted.
pub fn verify_and_strip_slice_with_fallback(data: &[u8], legacy_fallback: bool) -> Result<&[u8]> {
    if data.len() < 4 {
        return Err(Error::FilterError(
            "data too short for Fletcher-32 checksum".into(),
        ));
    }

    let payload_len = data.len() - 4;
    let payload = &data[..payload_len];
    let stored = u32::from_le_bytes([
        data[payload_len],
        data[payload_len + 1],
        data[payload_len + 2],
        data[payload_len + 3],
    ]);

    let computed = crate::checksum::fletcher32(payload);
    if computed == stored || (legacy_fallback && legacy_swap_checksum(computed) == stored) {
        return Ok(payload);
    }

    Err(Error::ChecksumMismatch {
        expected: stored,
        actual: computed,
    })
}

/// Verify Fletcher-32 checksum and strip it from the data.
///
/// The checksum is stored as the last 4 bytes of the chunk data.
pub fn verify_and_strip(data: &[u8]) -> Result<Vec<u8>> {
    verify_and_strip_slice_with_fallback(data, false).map(<[u8]>::to_vec)
}

/// Verify Fletcher-32 checksum with optional legacy HDF5 `< 1.6.3` fallback
/// and return an owned payload buffer.
pub fn verify_and_strip_with_fallback(data: &[u8], legacy_fallback: bool) -> Result<Vec<u8>> {
    verify_and_strip_slice_with_fallback(data, legacy_fallback).map(<[u8]>::to_vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_valid() {
        let payload = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
        let checksum = crate::checksum::fletcher32(&payload);
        let mut data = payload.clone();
        data.extend_from_slice(&checksum.to_le_bytes());
        let result = verify_and_strip(&data).unwrap();
        assert_eq!(result, payload);
    }

    #[test]
    fn verify_invalid() {
        let mut data = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
        data.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        assert!(verify_and_strip(&data).is_err());
        assert!(verify_and_strip_with_fallback(&data, true).is_err());
    }

    #[test]
    fn legacy_fallback_accepts_pre_163_swapped_checksum_and_rejects_corruption() {
        // Odd-length payload ensures both halfwords and odd-byte tail are exercised.
        let payload = vec![0x10, 0x20, 0x31, 0x42, 0x53, 0x64, 0x75];
        let standard = crate::checksum::fletcher32(&payload);
        let legacy = legacy_swap_checksum(standard);
        assert_ne!(legacy, standard);

        // Verify byte swap matches H5Zfletcher32.c [c[1], c[0], c[3], c[2]].
        let c = standard.to_ne_bytes();
        let expected_legacy = u32::from_ne_bytes([c[1], c[0], c[3], c[2]]);
        assert_eq!(legacy, expected_legacy);

        let mut encoded = payload.clone();
        encoded.extend_from_slice(&legacy.to_le_bytes());

        // Strict default mode must reject the legacy checksum.
        let err = verify_and_strip(&encoded).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }));

        // Opt-in fallback accepts the legacy checksum.
        assert_eq!(
            verify_and_strip_with_fallback(&encoded, true).unwrap(),
            payload
        );

        // Corrupted payload must fail in both strict and fallback modes.
        let mut corrupted = encoded;
        corrupted[2] ^= 0x01;
        assert!(matches!(
            verify_and_strip(&corrupted).unwrap_err(),
            Error::ChecksumMismatch { .. }
        ));
        assert!(matches!(
            verify_and_strip_with_fallback(&corrupted, true).unwrap_err(),
            Error::ChecksumMismatch { .. }
        ));
    }

    #[test]
    fn rejects_short_payload_in_both_modes() {
        assert!(verify_and_strip(&[1, 2, 3]).is_err());
        assert!(verify_and_strip_with_fallback(&[1, 2, 3], true).is_err());
    }
}
