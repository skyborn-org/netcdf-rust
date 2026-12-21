//! CF-1.13 §2.8 Climate and Forecast Aggregation (CFA) variable helpers.
//!
//! Parses and validates `aggregated_dimensions` on scalar aggregation variables
//! without performing any data-chunk reads.

use crate::cf::split_whitespace_names;
use crate::error::{Error, Result};
use crate::types::NcVariable;

/// Return `true` when `var` carries CF-1.13 §2.8 CFA aggregation attributes.
pub fn is_cfa_aggregation_variable(var: &NcVariable) -> bool {
    var.attribute("aggregated_dimensions").is_some() || var.attribute("aggregated_data").is_some()
}

/// Parse the blank-separated `aggregated_dimensions` attribute on a CF-1.13
/// aggregation variable.
pub fn parse_aggregated_dimensions(var: &NcVariable) -> Result<Vec<String>> {
    let Some(attr) = var.attribute("aggregated_dimensions") else {
        return Ok(Vec::new());
    };
    let Some(raw) = attr.value.as_string() else {
        return Err(Error::InvalidData(format!(
            "variable '{}' attribute 'aggregated_dimensions' must be a single string",
            var.name
        )));
    };
    let dims = split_whitespace_names(&raw);
    if dims.is_empty() {
        return Err(Error::InvalidData(format!(
            "variable '{}' attribute 'aggregated_dimensions' must not be empty",
            var.name
        )));
    }
    Ok(dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType};

    fn make_var(attrs: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: "tas".to_string(),
            dimensions: Vec::new(),
            dtype: NcType::Float,
            attributes: attrs,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn parses_valid_and_rejects_empty_or_non_string_aggregated_dimensions() {
        let valid = make_var(vec![NcAttribute {
            name: "aggregated_dimensions".to_string(),
            value: NcAttrValue::Chars("time lat lon".to_string()),
        }]);
        assert!(is_cfa_aggregation_variable(&valid));
        assert_eq!(
            parse_aggregated_dimensions(&valid).unwrap(),
            vec!["time", "lat", "lon"]
        );

        let empty = make_var(vec![NcAttribute {
            name: "aggregated_dimensions".to_string(),
            value: NcAttrValue::Chars("   ".to_string()),
        }]);
        assert!(parse_aggregated_dimensions(&empty).is_err());

        let non_str = make_var(vec![NcAttribute {
            name: "aggregated_dimensions".to_string(),
            value: NcAttrValue::Ints(vec![1]),
        }]);
        assert!(parse_aggregated_dimensions(&non_str).is_err());

        let plain = make_var(Vec::new());
        assert!(!is_cfa_aggregation_variable(&plain));
        assert!(parse_aggregated_dimensions(&plain).unwrap().is_empty());
    }
}
