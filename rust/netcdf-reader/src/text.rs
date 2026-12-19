//! Lossless text decoding shared across Classic and NetCDF-4 paths.
//!
//! Policy:
//! - When `_Encoding` explicitly selects ISO-8859-1 / Latin-1, bytes are mapped
//!   1:1 to Unicode scalar values `U+0000..=U+00FF`.
//! - Otherwise (default, `utf-8`, `ascii`, or any other label), bytes are
//!   decoded as UTF-8 when valid, falling back to lossless 1:1 Latin-1 mapping
//!   when invalid. Replacement characters (`U+FFFD`) are never introduced and
//!   plain text attributes/variables do not fail on legacy 8-bit encodings.

use crate::types::NcVariable;

/// Return the declared CF `_Encoding` attribute string on a variable, if any.
pub(crate) fn variable_encoding(var: &NcVariable) -> Option<String> {
    var.attribute("_Encoding")?.value.as_string()
}

/// Strip trailing NUL (`0x00`) bytes from a raw byte slice.
pub(crate) fn trim_trailing_nuls(bytes: &[u8]) -> &[u8] {
    let end = bytes
        .iter()
        .rposition(|&b| b != 0)
        .map_or(0, |idx| idx.saturating_add(1));
    bytes.get(..end).unwrap_or_default()
}

/// Returns `true` when `encoding` names ISO-8859-1 / Latin-1.
pub(crate) fn is_latin1_encoding(encoding: &str) -> bool {
    let normalized = encoding.trim().to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "latin-1" | "latin1" | "iso-8859-1" | "iso8859-1" | "iso_8859_1" | "iso8859_1"
    )
}

/// Decode raw text bytes losslessly, honoring an optional `_Encoding` attribute.
pub(crate) fn decode_bytes_lossless(bytes: &[u8], declared_encoding: Option<&str>) -> String {
    if declared_encoding.is_some_and(is_latin1_encoding) {
        return bytes_as_latin1(bytes);
    }
    match std::str::from_utf8(bytes) {
        Ok(valid) => valid.to_owned(),
        Err(_) => bytes_as_latin1(bytes),
    }
}

/// Bijective byte-to-Unicode-scalar mapping (ISO-8859-1 / Latin-1).
pub(crate) fn bytes_as_latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| char::from(b)).collect()
}

#[cfg(feature = "netcdf4")]
pub(crate) fn trim_hdf5_string_padding(bytes: &[u8], padding: hdf5_reader::StringPadding) -> &[u8] {
    match padding {
        hdf5_reader::StringPadding::NullTerminate => {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            bytes.get(..end).unwrap_or_default()
        }
        hdf5_reader::StringPadding::NullPad => trim_trailing_nuls(bytes),
        hdf5_reader::StringPadding::SpacePad => {
            let end = bytes
                .iter()
                .rposition(|&b| b != b' ')
                .map_or(0, |idx| idx.saturating_add(1));
            bytes.get(..end).unwrap_or_default()
        }
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn decode_hdf5_string_bytes(
    bytes: &[u8],
    padding: hdf5_reader::StringPadding,
    _h5_encoding: hdf5_reader::StringEncoding,
    declared_encoding: Option<&str>,
) -> String {
    let trimmed = trim_hdf5_string_padding(bytes, padding);
    decode_bytes_lossless(trimmed, declared_encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_utf8_decodes_cleanly_by_default() {
        assert_eq!(decode_bytes_lossless("Zürich".as_bytes(), None), "Zürich");
        assert_eq!(decode_bytes_lossless("µm".as_bytes(), Some("utf-8")), "µm");
    }

    #[test]
    fn invalid_utf8_falls_back_to_latin1_without_replacement() {
        let decoded = decode_bytes_lossless(b"Universit\xe4t Z\xfcrich", None);
        assert_eq!(decoded, "Universität Zürich");
        assert!(!decoded.contains('\u{FFFD}'));
    }

    #[test]
    fn explicit_latin1_encoding_maps_bytes_directly() {
        // 0xC3 0xA9 is valid UTF-8 for 'é', but under explicit latin-1 it is two chars.
        let decoded = decode_bytes_lossless(b"\xc3\xa9", Some("ISO-8859-1"));
        assert_eq!(decoded, "Ã©");
        assert_eq!(
            decode_bytes_lossless(b"Z\xfcrich", Some("latin-1")),
            "Zürich"
        );
    }

    #[test]
    fn trim_trailing_nuls_stops_at_last_nonzero_byte() {
        assert_eq!(trim_trailing_nuls(b"Z\xfcrich\0\0"), b"Z\xfcrich");
        assert_eq!(trim_trailing_nuls(b"\0\0"), b"");
    }
}
