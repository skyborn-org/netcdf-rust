//! _FillValue / missing_value masking for NetCDF variables.
//!
//! Replaces fill/missing values with NaN according to CF conventions.
//! Checks `_FillValue`, `missing_value`, `valid_min`, `valid_max`, and `valid_range`.
//! When `_FillValue` is absent, the type's NetCDF default fill value (`NC_FILL_*`)
//! is applied by default (matching libnetcdf and netCDF4-python), except for
//! `NC_BYTE` (`i1`), `NC_CHAR`, and `NC_STRING`.

use ndarray::ArrayD;
use netcdf_core::{
    NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};

use crate::types::{NcType, NcVariable};
use crate::unpack::SignParams;

/// Return the NetCDF default fill value used for implicit CF masking.
///
/// `NC_BYTE` (`i1`), `NC_CHAR`, `NC_STRING`, and user-defined types return
/// `None` so signed byte data containing `-127` is not silently masked.
///
/// Note: for `Int64` and `UInt64`, converting the sentinel to `f64` rounds to
/// the nearest representable `f64`, matching `read_variable_as_f64`.
pub fn default_fill_value(dtype: &NcType) -> Option<f64> {
    match dtype {
        NcType::Short => Some(f64::from(NC_FILL_SHORT)),
        NcType::Int => Some(f64::from(NC_FILL_INT)),
        NcType::Int64 => Some(NC_FILL_INT64 as f64),
        NcType::Float => Some(f64::from(NC_FILL_FLOAT)),
        NcType::Double => Some(NC_FILL_DOUBLE),
        NcType::UByte => Some(f64::from(NC_FILL_UBYTE)),
        NcType::UShort => Some(f64::from(NC_FILL_USHORT)),
        NcType::UInt => Some(f64::from(NC_FILL_UINT)),
        NcType::UInt64 => Some(NC_FILL_UINT64 as f64),
        NcType::Byte
        | NcType::Char
        | NcType::String
        | NcType::Enum { .. }
        | NcType::Compound { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. }
        | NcType::VLen { .. } => None,
    }
}

/// Parameters for masking invalid data.
#[derive(Debug, Clone)]
pub struct MaskParams {
    pub fill_value: Option<f64>,
    /// `missing_value` may be a vector, each element marking missing data.
    pub missing_values: Vec<f64>,
    pub valid_min: Option<f64>,
    pub valid_max: Option<f64>,
}

impl MaskParams {
    /// Extract masking parameters from a variable's attributes, applying the
    /// type's NetCDF default fill value when `_FillValue` is absent (excluding
    /// `NC_BYTE`, `NC_CHAR`, and `NC_STRING`).
    ///
    /// Values are converted to the variable's stored type, as it is what they are compared
    /// with, and take any signedness its `_Unsigned` attribute declares.
    pub fn from_variable(var: &NcVariable) -> Option<Self> {
        Self::from_variable_with_options(var, true)
    }

    /// Extract masking parameters with explicit control over implicit default
    /// fill masking (`mask_default_fill`).
    pub fn from_variable_with_options(var: &NcVariable, mask_default_fill: bool) -> Option<Self> {
        let sign = SignParams::from_variable(var);
        let value = |value: f64| {
            let value = if var.dtype == NcType::Float {
                f64::from(value as f32)
            } else {
                value
            };
            sign.map_or(value, |sign| sign.reinterpret(value))
        };
        let scalar = |name: &str| {
            var.attribute(name)
                .and_then(|a| a.value.as_f64())
                .map(value)
        };

        let fill = if var.attribute("_FillValue").is_some() {
            scalar("_FillValue")
        } else if mask_default_fill {
            default_fill_value(&var.dtype).map(value)
        } else {
            None
        };
        let missing: Vec<f64> = var
            .attribute("missing_value")
            .and_then(|a| a.value.as_f64_vec())
            .unwrap_or_default()
            .into_iter()
            .map(value)
            .collect();

        // valid_range takes precedence over valid_min/valid_max individually
        let (vmin, vmax) = if let Some(range) = var
            .attribute("valid_range")
            .and_then(|a| a.value.as_f64_vec())
        {
            if range.len() >= 2 {
                (Some(value(range[0])), Some(value(range[1])))
            } else {
                (None, None)
            }
        } else {
            (scalar("valid_min"), scalar("valid_max"))
        };

        if fill.is_none() && missing.is_empty() && vmin.is_none() && vmax.is_none() {
            return None;
        }

        Some(MaskParams {
            fill_value: fill,
            missing_values: missing,
            valid_min: vmin,
            valid_max: vmax,
        })
    }

    /// Replace fill/missing values with NaN and mask values outside valid range.
    ///
    /// NaN data stays NaN, so a NaN fill value needs no comparison of its own.
    pub fn apply(&self, data: &mut ArrayD<f64>) {
        data.mapv_inplace(|v| if self.masks(v) { f64::NAN } else { v });
    }

    /// Replace fill/missing values with NaN in an `f32` array without widening.
    pub fn apply_f32(&self, data: &mut ArrayD<f32>) {
        data.mapv_inplace(|v| {
            if self.masks(f64::from(v)) {
                f32::NAN
            } else {
                v
            }
        });
    }

    fn masks(&self, v: f64) -> bool {
        self.fill_value == Some(v)
            || self.missing_values.contains(&v)
            || self.valid_min.is_some_and(|vmin| v < vmin)
            || self.valid_max.is_some_and(|vmax| v > vmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType, NcVariable};
    use ndarray::arr1;

    fn make_var_typed(dtype: NcType, attrs: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: "test".into(),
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

    fn make_var(attrs: Vec<NcAttribute>) -> NcVariable {
        make_var_typed(NcType::Float, attrs)
    }

    #[test]
    fn default_fill_applies_to_non_byte_types_and_can_be_disabled() {
        let float_var = make_var_typed(NcType::Float, vec![]);
        let params = MaskParams::from_variable(&float_var).unwrap();
        assert_eq!(params.fill_value, Some(f64::from(NC_FILL_FLOAT)));
        let mut data = arr1(&[1.0, f64::from(NC_FILL_FLOAT), 3.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], 1.0);
        assert!(data[[1]].is_nan());
        assert_eq!(data[[2]], 3.0);

        assert!(MaskParams::from_variable_with_options(&float_var, false).is_none());

        let byte_var = make_var_typed(NcType::Byte, vec![]);
        assert!(MaskParams::from_variable(&byte_var).is_none());

        let char_var = make_var_typed(NcType::Char, vec![]);
        assert!(MaskParams::from_variable(&char_var).is_none());
    }

    #[test]
    fn default_fill_covers_signed_unsigned_and_floating_types() {
        let cases = [
            (NcType::Short, f64::from(NC_FILL_SHORT)),
            (NcType::Int, f64::from(NC_FILL_INT)),
            (NcType::Int64, NC_FILL_INT64 as f64),
            (NcType::UByte, f64::from(NC_FILL_UBYTE)),
            (NcType::UShort, f64::from(NC_FILL_USHORT)),
            (NcType::UInt, f64::from(NC_FILL_UINT)),
            (NcType::UInt64, NC_FILL_UINT64 as f64),
            (NcType::Float, f64::from(NC_FILL_FLOAT)),
            (NcType::Double, NC_FILL_DOUBLE),
        ];
        for (dtype, expected) in cases {
            let var = make_var_typed(dtype, vec![]);
            let params = MaskParams::from_variable(&var).unwrap();
            assert_eq!(params.fill_value, Some(expected));
        }
    }

    #[test]
    fn unsigned_short_reinterprets_default_fill_value() {
        let var = make_var_typed(
            NcType::Short,
            vec![NcAttribute {
                name: "_Unsigned".into(),
                value: NcAttrValue::Chars("true".into()),
            }],
        );
        let params = MaskParams::from_variable(&var).unwrap();
        // Default short fill -32767 reinterpreted as unsigned u16 is 32769.
        assert_eq!(params.fill_value, Some(32769.0));
        let mut data = arr1(&[1.0, 32769.0, 65535.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], 1.0);
        assert!(data[[1]].is_nan());
        assert_eq!(data[[2]], 65535.0);
    }

    #[test]
    fn explicit_fill_value_overrides_default_fill() {
        let var = make_var_typed(
            NcType::Short,
            vec![NcAttribute {
                name: "_FillValue".into(),
                value: NcAttrValue::Shorts(vec![-9999]),
            }],
        );
        let params = MaskParams::from_variable(&var).unwrap();
        assert_eq!(params.fill_value, Some(-9999.0));
        let mut data = arr1(&[f64::from(NC_FILL_SHORT), -9999.0, 3.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], f64::from(NC_FILL_SHORT));
        assert!(data[[1]].is_nan());
        assert_eq!(data[[2]], 3.0);
    }

    #[test]
    fn fill_value() {
        let var = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Floats(vec![-9999.0]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[1.0, -9999.0, 3.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], 1.0);
        assert!(data[[1]].is_nan());
        assert_eq!(data[[2]], 3.0);
    }

    #[test]
    fn missing_value() {
        let var = make_var(vec![NcAttribute {
            name: "missing_value".into(),
            value: NcAttrValue::Doubles(vec![-999.0]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[-999.0, 5.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
        assert_eq!(data[[1]], 5.0);
    }

    #[test]
    fn every_element_of_a_missing_value_vector_masks() {
        let var = make_var(vec![NcAttribute {
            name: "missing_value".into(),
            value: NcAttrValue::Doubles(vec![-1.0, -2.0]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[1.0, -1.0, -2.0, 3.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], 1.0);
        assert!(data[[1]].is_nan());
        assert!(data[[2]].is_nan());
        assert_eq!(data[[3]], 3.0);
    }

    #[test]
    fn a_double_fill_value_masks_float_data() {
        // 1e20 has no exact f32 form, so the stored value widens to something else.
        let var = make_var(vec![NcAttribute {
            name: "missing_value".into(),
            value: NcAttrValue::Doubles(vec![1e20]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[f64::from(1e20_f32), 1.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
        assert_eq!(data[[1]], 1.0);
    }

    #[test]
    fn a_nan_fill_value_keeps_nan_data_masked() {
        let var = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Floats(vec![f32::NAN]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[f64::NAN, 1.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
        assert_eq!(data[[1]], 1.0);
    }

    #[test]
    fn zero_fill_values_mask_negative_zero() {
        let var = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Floats(vec![0.0]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[-0.0, 1.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
    }

    #[test]
    fn unsigned_attribute_reinterprets_mask_values() {
        let var = NcVariable {
            dtype: NcType::Short,
            ..make_var(vec![
                NcAttribute {
                    name: "_Unsigned".into(),
                    value: NcAttrValue::Chars("true".into()),
                },
                NcAttribute {
                    name: "_FillValue".into(),
                    value: NcAttrValue::Shorts(vec![-1]),
                },
                NcAttribute {
                    name: "valid_range".into(),
                    value: NcAttrValue::Shorts(vec![0, -2]),
                },
            ])
        };
        let params = MaskParams::from_variable(&var).unwrap();
        assert_eq!(params.fill_value, Some(65535.0));
        assert_eq!(params.valid_min, Some(0.0));
        assert_eq!(params.valid_max, Some(65534.0));
    }

    #[test]
    fn valid_range() {
        let var = make_var(vec![NcAttribute {
            name: "valid_range".into(),
            value: NcAttrValue::Doubles(vec![0.0, 100.0]),
        }]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[-5.0, 50.0, 150.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
        assert_eq!(data[[1]], 50.0);
        assert!(data[[2]].is_nan());
    }

    #[test]
    fn valid_min_max() {
        let var = make_var(vec![
            NcAttribute {
                name: "valid_min".into(),
                value: NcAttrValue::Doubles(vec![0.0]),
            },
            NcAttribute {
                name: "valid_max".into(),
                value: NcAttrValue::Doubles(vec![50.0]),
            },
        ]);
        let params = MaskParams::from_variable(&var).unwrap();
        let mut data = arr1(&[-1.0, 25.0, 51.0]).into_dyn();
        params.apply(&mut data);
        assert!(data[[0]].is_nan());
        assert_eq!(data[[1]], 25.0);
        assert!(data[[2]].is_nan());
    }
}
