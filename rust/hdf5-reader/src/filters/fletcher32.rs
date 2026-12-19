use crate::error::{Error, Result};

/// Verify Fletcher-32 checksum and return the payload slice without copying.
///
/// The checksum is stored as the last 4 bytes of the chunk data.
pub fn verify_and_strip_slice(data: &[u8]) -> Result<&[u8]> {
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
    if computed != stored {
        return Err(Error::ChecksumMismatch {
            expected: stored,
            actual: computed,
        });
    }

    Ok(payload)
}

/// Verify Fletcher-32 checksum and strip it from the data.
///
/// The checksum is stored as the last 4 bytes of the chunk data.
pub fn verify_and_strip(data: &[u8]) -> Result<Vec<u8>> {
    verify_and_strip_slice(data).map(<[u8]>::to_vec)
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
    }
}
