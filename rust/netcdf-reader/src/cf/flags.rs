//! CF §3.5 flag variable decoder (`flag_values`, `flag_masks`, `flag_meanings`).
//!
//! Preserves full integer width via `i128` (zero floating-point rounding on
//! 64-bit masks/values) and supports mutually exclusive enumerated values,
//! overlapping bitmasks, and combined `flag_masks` + `flag_values` semantics.

use ndarray::ArrayD;

use crate::error::{Error, Result};
use crate::types::NcVariable;

use super::{
    checked_shape_product, integer_attr_vec_i128, split_whitespace_names, RawIntegerArray,
};

/// One decoded CF §3.5 flag entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfFlagEntry {
    pub meaning: String,
    pub value: Option<i128>,
    pub mask: Option<i128>,
}

/// Parsed and validated CF §3.5 flag metadata for a variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfFlagMetadata {
    pub entries: Vec<CfFlagEntry>,
}

impl CfFlagMetadata {
    /// Parse and validate `flag_values`, `flag_masks`, and `flag_meanings` on `var`.
    ///
    /// Returns `Ok(None)` when none of those attributes are present.
    pub fn from_variable(var: &NcVariable) -> Result<Option<Self>> {
        let flag_values = integer_attr_vec_i128(var, "flag_values")?;
        let flag_masks = integer_attr_vec_i128(var, "flag_masks")?;
        let meanings_attr = var.attribute("flag_meanings");

        if flag_values.is_none() && flag_masks.is_none() && meanings_attr.is_none() {
            return Ok(None);
        }

        let Some(m_attr) = meanings_attr else {
            return Err(Error::InvalidData(format!(
                "variable '{}' declares flag_values/flag_masks without 'flag_meanings'",
                var.name
            )));
        };
        let Some(raw_meanings) = m_attr.value.as_string() else {
            return Err(Error::InvalidData(format!(
                "'flag_meanings' attribute on '{}' must be a string",
                var.name
            )));
        };
        let meanings = split_whitespace_names(&raw_meanings);
        if meanings.is_empty() {
            return Err(Error::InvalidData(format!(
                "'flag_meanings' attribute on '{}' is empty",
                var.name
            )));
        }
        if flag_values.is_none() && flag_masks.is_none() {
            return Err(Error::InvalidData(format!(
                "'flag_meanings' on '{}' requires 'flag_values' and/or 'flag_masks'",
                var.name
            )));
        }

        let validate_attr = |name: &str,
                             attr: Option<(crate::types::NcType, Vec<i128>)>|
         -> Result<Option<Vec<i128>>> {
            let Some((dtype, vals)) = attr else {
                return Ok(None);
            };
            if dtype != var.dtype {
                return Err(Error::InvalidData(format!(
                    "'{name}' dtype {dtype:?} on '{}' does not match variable dtype {:?}",
                    var.name, var.dtype
                )));
            }
            if vals.len() != meanings.len() {
                return Err(Error::InvalidData(format!(
                    "'{name}' length {} does not match 'flag_meanings' length {} on '{}'",
                    vals.len(),
                    meanings.len(),
                    var.name
                )));
            }
            Ok(Some(vals))
        };
        let values = validate_attr("flag_values", flag_values)?;
        let masks = validate_attr("flag_masks", flag_masks)?;

        let entries = meanings
            .into_iter()
            .enumerate()
            .map(|(idx, meaning)| CfFlagEntry {
                meaning,
                value: values.as_ref().map(|vs| vs[idx]),
                mask: masks.as_ref().map(|ms| ms[idx]),
            })
            .collect();

        Ok(Some(Self { entries }))
    }

    /// Look up one flag entry by its CF `flag_meanings` name.
    pub fn entry(&self, name: &str) -> Option<&CfFlagEntry> {
        self.entries.iter().find(|entry| entry.meaning == name)
    }

    /// Return whether `raw` activates `entry` under CF §3.5 semantics:
    /// - `flag_masks` + `flag_values`: `(raw & mask) == value`
    /// - `flag_masks` only: `(raw & mask) != 0`
    /// - `flag_values` only: `raw == value`
    pub fn matches_entry(entry: &CfFlagEntry, raw: i128) -> bool {
        match (entry.mask, entry.value) {
            (Some(mask), Some(value)) => (raw & mask) == value,
            (Some(mask), None) => (raw & mask) != 0,
            (None, Some(value)) => raw == value,
            (None, None) => false,
        }
    }

    /// Decode all matching `flag_meanings` labels for a single exact integer value.
    pub fn decode_flag_labels(&self, raw: i128) -> Vec<&str> {
        self.entries
            .iter()
            .filter(|entry| Self::matches_entry(entry, raw))
            .map(|entry| entry.meaning.as_str())
            .collect()
    }

    /// Decode a boolean mask array for the named flag over a flat integer array and shape.
    pub fn decode_flag_mask(
        &self,
        name: &str,
        data: &RawIntegerArray,
        shape: &[usize],
    ) -> Result<ArrayD<bool>> {
        let entry = self.entry(name).ok_or_else(|| {
            Error::InvalidData(format!(
                "flag meaning '{name}' not declared in flag metadata"
            ))
        })?;
        let expected = checked_shape_product(shape, "flag mask shape")?;
        if data.len() != expected {
            return Err(Error::InvalidData(format!(
                "flag array length {} does not match shape {:?} ({expected})",
                data.len(),
                shape
            )));
        }
        let mut mask = Vec::with_capacity(data.len());
        for i in 0..data.len() {
            let raw = data
                .get_i128(i)
                .ok_or_else(|| Error::InvalidData(format!("flag array index {i} out of bounds")))?;
            mask.push(Self::matches_entry(entry, raw));
        }
        ArrayD::from_shape_vec(ndarray::IxDyn(shape), mask)
            .map_err(|e| Error::InvalidData(format!("invalid flag mask shape: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType};

    fn make_flag_var(dtype: NcType, attrs: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: "qc".into(),
            dimensions: vec![],
            dtype,
            attributes: attrs,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn decodes_mutually_exclusive_flag_values() {
        let var = make_flag_var(
            NcType::UByte,
            vec![
                NcAttribute {
                    name: "flag_values".into(),
                    value: NcAttrValue::UBytes(vec![0, 1, 2]),
                },
                NcAttribute {
                    name: "flag_meanings".into(),
                    value: NcAttrValue::Chars("clear cloud land".into()),
                },
            ],
        );
        let meta = CfFlagMetadata::from_variable(&var).unwrap().unwrap();
        assert_eq!(meta.decode_flag_labels(1), vec!["cloud"]);
        let mask = meta
            .decode_flag_mask("land", &RawIntegerArray::U8(vec![0, 1, 2, 2]), &[2, 2])
            .unwrap();
        assert!(!mask[[0, 0]]);
        assert!(mask[[1, 0]]);
        assert!(mask[[1, 1]]);
    }

    #[test]
    fn decodes_overlapping_and_combined_flag_masks_and_u64_bits() {
        let hi_bit = 1u64 << 62;
        let var = make_flag_var(
            NcType::UInt64,
            vec![
                NcAttribute {
                    name: "flag_masks".into(),
                    value: NcAttrValue::UInt64s(vec![0x3, 0x3, hi_bit]),
                },
                NcAttribute {
                    name: "flag_values".into(),
                    value: NcAttrValue::UInt64s(vec![0x1, 0x2, hi_bit]),
                },
                NcAttribute {
                    name: "flag_meanings".into(),
                    value: NcAttrValue::Chars("low_qual med_qual high_bit".into()),
                },
            ],
        );
        let meta = CfFlagMetadata::from_variable(&var).unwrap().unwrap();
        assert_eq!(
            meta.decode_flag_labels(i128::from(0x2u64 | hi_bit)),
            vec!["med_qual", "high_bit"]
        );
        let mask = meta
            .decode_flag_mask(
                "high_bit",
                &RawIntegerArray::U64(vec![0, hi_bit, hi_bit + 1, 0x3]),
                &[4],
            )
            .unwrap();
        assert_eq!(mask.as_slice().unwrap(), &[false, true, true, false]);
    }

    #[test]
    fn rejects_mismatched_flag_lengths_and_dtypes() {
        let mismatch = make_flag_var(
            NcType::UByte,
            vec![
                NcAttribute {
                    name: "flag_values".into(),
                    value: NcAttrValue::UBytes(vec![0, 1]),
                },
                NcAttribute {
                    name: "flag_meanings".into(),
                    value: NcAttrValue::Chars("only_one".into()),
                },
            ],
        );
        assert!(matches!(
            CfFlagMetadata::from_variable(&mismatch),
            Err(Error::InvalidData(_))
        ));

        let bad_dtype = make_flag_var(
            NcType::Int,
            vec![
                NcAttribute {
                    name: "flag_masks".into(),
                    value: NcAttrValue::UBytes(vec![1, 2]),
                },
                NcAttribute {
                    name: "flag_meanings".into(),
                    value: NcAttrValue::Chars("a b".into()),
                },
            ],
        );
        assert!(matches!(
            CfFlagMetadata::from_variable(&bad_dtype),
            Err(Error::InvalidData(_))
        ));
    }

    #[test]
    fn decodes_masks_only_overlapping_bits() {
        let var = make_flag_var(
            NcType::UByte,
            vec![
                NcAttribute {
                    name: "flag_masks".into(),
                    value: NcAttrValue::UBytes(vec![1, 2, 4]),
                },
                NcAttribute {
                    name: "flag_meanings".into(),
                    value: NcAttrValue::Chars("bit0 bit1 bit2".into()),
                },
            ],
        );
        let meta = CfFlagMetadata::from_variable(&var).unwrap().unwrap();
        assert_eq!(meta.decode_flag_labels(5), vec!["bit0", "bit2"]);
    }
}
