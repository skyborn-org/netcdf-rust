//! scale_factor / add_offset unpacking for NetCDF variables.
//!
//! The CF convention defines:
//!   `actual_value = stored_value * scale_factor + add_offset`
//!
//! Defaults: `scale_factor = 1.0`, `add_offset = 0.0`.
//!
//! Following CF/xarray (`_choose_float_dtype`) and netCDF4-python semantics,
//! variables whose packed type is 16 bits or narrower (or `float32`) and whose
//! `scale_factor`/`add_offset` attributes are `float32` or narrow integers
//! compute in `f32` precision so results match netCDF-C/xarray bitwise.
//!
//! The `_Unsigned` attribute marks integers stored in the type of the opposite signedness,
//! usually because the classic format had no unsigned types. [`SignParams`] recovers their
//! values, which comes before masking and unpacking.

use ndarray::ArrayD;

use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcType, NcVariable};

/// Target floating-point precision implied by packed data and scale attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnpackDtype {
    /// Compute `stored * scale_factor + add_offset` in `f32` precision.
    Float32,
    /// Compute `stored * scale_factor + add_offset` in `f64` precision.
    Float64,
}

/// How to reinterpret integers whose `_Unsigned` attribute contradicts their stored type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignParams {
    bits: u32,
    modulus: f64,
    to_unsigned: bool,
}

impl SignParams {
    /// Returns `None` unless the variable is an integer whose `_Unsigned` attribute says its
    /// signedness differs from the stored type.
    pub fn from_variable(var: &NcVariable) -> Option<Self> {
        let unsigned = var.attribute("_Unsigned")?.value.as_string()?;
        let unsigned = if unsigned.eq_ignore_ascii_case("true") {
            true
        } else if unsigned.eq_ignore_ascii_case("false") {
            false
        } else {
            return None;
        };

        let (bits, stored_unsigned): (u32, bool) = match var.dtype {
            NcType::Byte => (8, false),
            NcType::Short => (16, false),
            NcType::Int => (32, false),
            NcType::Int64 => (64, false),
            NcType::UByte => (8, true),
            NcType::UShort => (16, true),
            NcType::UInt => (32, true),
            NcType::UInt64 => (64, true),
            _ => return None,
        };

        (unsigned != stored_unsigned).then_some(SignParams {
            bits,
            modulus: 2f64.powi(bits as i32),
            to_unsigned: unsigned,
        })
    }

    pub(crate) fn is_to_unsigned(&self) -> bool {
        self.to_unsigned
    }

    /// Reinterpret one integer in exact `i128` arithmetic without `f64` rounding.
    pub(crate) fn reinterpret_i128(&self, value: i128) -> i128 {
        let modulus = 1i128 << self.bits;
        let half = modulus >> 1;
        if self.to_unsigned && value < 0 && value >= -half {
            value + modulus
        } else if !self.to_unsigned && value >= half && value < modulus {
            value - modulus
        } else {
            value
        }
    }

    /// The value of one stored integer under the signedness `_Unsigned` declares.
    pub fn reinterpret(&self, value: f64) -> f64 {
        if self.to_unsigned && value < 0.0 {
            value + self.modulus
        } else if !self.to_unsigned && value >= self.modulus / 2.0 {
            value - self.modulus
        } else {
            value
        }
    }

    /// Reinterpret every value in `data`.
    pub fn apply(&self, data: &mut ArrayD<f64>) {
        data.mapv_inplace(|value| self.reinterpret(value));
    }

    /// Reinterpret every value in an `f32` array.
    pub fn apply_f32(&self, data: &mut ArrayD<f32>) {
        data.mapv_inplace(|value| self.reinterpret(f64::from(value)) as f32);
    }
}

/// Parameters for unpacking packed variable data.
#[derive(Debug, Clone, Copy)]
pub struct UnpackParams {
    pub scale_factor: f64,
    pub add_offset: f64,
    /// Precision selected by CF/xarray dtype promotion rules.
    pub preferred_dtype: UnpackDtype,
}

impl UnpackParams {
    /// Extract and validate unpacking parameters from a variable's attributes.
    ///
    /// Returns `Ok(None)` when neither `scale_factor` nor `add_offset` is present.
    /// Returns `Err(Error::InvalidData)` when either attribute has length != 1
    /// or holds text / non-numeric data.
    pub fn try_from_variable(var: &NcVariable) -> Result<Option<Self>> {
        let scale = parse_scale_attr(var, "scale_factor")?;
        let offset = parse_scale_attr(var, "add_offset")?;

        if scale.is_none() && offset.is_none() {
            return Ok(None);
        }

        let preferred_dtype = preferred_unpack_dtype(
            &var.dtype,
            scale.is_none_or(|(_, narrow)| narrow),
            offset.is_none_or(|(_, narrow)| narrow),
        );

        Ok(Some(UnpackParams {
            scale_factor: scale.map_or(1.0, |(v, _)| v),
            add_offset: offset.map_or(0.0, |(v, _)| v),
            preferred_dtype,
        }))
    }

    /// Extract unpacking parameters, returning `None` when absent or invalid.
    ///
    /// Prefer [`UnpackParams::try_from_variable`] when malformed multi-element
    /// or text scale attributes should be rejected.
    pub fn from_variable(var: &NcVariable) -> Option<Self> {
        Self::try_from_variable(var).ok().flatten()
    }

    /// Apply unpacking to a single `f64` value using `preferred_dtype` precision.
    pub(crate) fn apply_value(&self, value: f64) -> f64 {
        if self.scale_factor == 1.0 && self.add_offset == 0.0 {
            return value;
        }
        match self.preferred_dtype {
            UnpackDtype::Float32 => f64::from(self.apply_value_f32(value as f32)),
            UnpackDtype::Float64 => value * self.scale_factor + self.add_offset,
        }
    }

    /// Apply unpacking to a single `f32` value.
    pub(crate) fn apply_value_f32(&self, value: f32) -> f32 {
        if self.scale_factor == 1.0 && self.add_offset == 0.0 {
            return value;
        }
        let scale = self.scale_factor as f32;
        let offset = self.add_offset as f32;
        value * scale + offset
    }

    /// Apply unpacking in-place to an `f64` array.
    ///
    /// When `preferred_dtype` is [`UnpackDtype::Float32`], arithmetic executes in
    /// `f32` before widening back to `f64` so values match netCDF-C/xarray.
    pub fn apply(&self, data: &mut ArrayD<f64>) {
        if self.scale_factor == 1.0 && self.add_offset == 0.0 {
            return;
        }
        data.mapv_inplace(|v| self.apply_value(v));
    }

    /// Apply unpacking in-place to an `f32` array.
    pub fn apply_f32(&self, data: &mut ArrayD<f32>) {
        if self.scale_factor == 1.0 && self.add_offset == 0.0 {
            return;
        }
        data.mapv_inplace(|v| self.apply_value_f32(v));
    }
}

/// Select CF/xarray unpack precision from variable and scale/offset narrowness.
pub(crate) fn preferred_unpack_dtype(
    var_dtype: &NcType,
    scale_is_narrow: bool,
    offset_is_narrow: bool,
) -> UnpackDtype {
    let var_is_narrow = matches!(
        var_dtype,
        NcType::Byte | NcType::UByte | NcType::Short | NcType::UShort | NcType::Float
    );
    if var_is_narrow && scale_is_narrow && offset_is_narrow {
        UnpackDtype::Float32
    } else {
        UnpackDtype::Float64
    }
}

/// Parse a numeric vector attribute used for scaling/calibration.
/// Returns `Ok(Some((values, is_narrow_for_f32)))` when present and valid.
pub(crate) fn parse_scale_vec_attr(
    var: &NcVariable,
    name: &str,
) -> Result<Option<(Vec<f64>, bool)>> {
    let Some(attr) = var.attribute(name) else {
        return Ok(None);
    };

    macro_rules! numeric_vec {
        ($vec:expr, $narrow:expr) => {
            Ok(Some(($vec.iter().map(|&x| x as f64).collect(), $narrow)))
        };
    }

    match &attr.value {
        NcAttrValue::Bytes(v) => numeric_vec!(v, true),
        NcAttrValue::UBytes(v) => numeric_vec!(v, true),
        NcAttrValue::Shorts(v) => numeric_vec!(v, true),
        NcAttrValue::UShorts(v) => numeric_vec!(v, true),
        NcAttrValue::Floats(v) => numeric_vec!(v, true),
        NcAttrValue::Ints(v) => numeric_vec!(v, false),
        NcAttrValue::UInts(v) => numeric_vec!(v, false),
        NcAttrValue::Int64s(v) => numeric_vec!(v, false),
        NcAttrValue::UInt64s(v) => numeric_vec!(v, false),
        NcAttrValue::Doubles(v) => numeric_vec!(v, false),
        NcAttrValue::Chars(_) | NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => {
            Err(Error::InvalidData(format!(
                "attribute '{name}' on variable '{}' must be numeric, got non-numeric value",
                var.name
            )))
        }
    }
}

/// Parse a scalar numeric `scale_factor` or `add_offset` attribute.
/// Returns `Ok(Some((value, is_narrow_for_f32)))` when present and valid.
fn parse_scale_attr(var: &NcVariable, name: &str) -> Result<Option<(f64, bool)>> {
    let Some((values, narrow)) = parse_scale_vec_attr(var, name)? else {
        return Ok(None);
    };
    if values.len() != 1 {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' on variable '{}' must have length 1, got {}",
            var.name,
            values.len()
        )));
    }
    Ok(Some((values[0], narrow)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType, NcVariable};
    use ndarray::arr1;

    fn make_var(attrs: Vec<NcAttribute>) -> NcVariable {
        typed_var(NcType::Int, attrs)
    }

    fn typed_var(dtype: NcType, attributes: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: "test".into(),
            dimensions: vec![],
            dtype,
            attributes,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    fn unsigned_attr(value: &str) -> Vec<NcAttribute> {
        vec![NcAttribute {
            name: "_Unsigned".into(),
            value: NcAttrValue::Chars(value.into()),
        }]
    }

    #[test]
    fn unsigned_true_recovers_values_of_signed_storage() {
        let cases = [
            (NcType::Byte, -1.0, 255.0),
            (NcType::Short, -32768.0, 32768.0),
            (NcType::Int, -1.0, 4294967295.0),
            (NcType::Short, 5.0, 5.0),
        ];
        for (dtype, stored, expected) in cases {
            let var = typed_var(dtype, unsigned_attr("true"));
            let params = SignParams::from_variable(&var).unwrap();
            assert_eq!(params.reinterpret(stored), expected);
        }
    }

    #[test]
    fn unsigned_false_recovers_values_of_unsigned_storage() {
        let var = typed_var(NcType::UShort, unsigned_attr("False"));
        let params = SignParams::from_variable(&var).unwrap();
        assert_eq!(params.reinterpret(65535.0), -1.0);
        assert_eq!(params.reinterpret(32768.0), -32768.0);
        assert_eq!(params.reinterpret(32767.0), 32767.0);
    }

    #[test]
    fn sign_params_need_a_contradiction_with_the_stored_type() {
        for (dtype, value) in [
            (NcType::Short, "false"),
            (NcType::UShort, "true"),
            (NcType::Float, "true"),
            (NcType::Short, "maybe"),
        ] {
            assert!(SignParams::from_variable(&typed_var(dtype, unsigned_attr(value))).is_none());
        }
        assert!(SignParams::from_variable(&typed_var(NcType::Short, vec![])).is_none());
    }

    #[test]
    fn reinterpreting_leaves_nan_alone() {
        let var = typed_var(NcType::Short, unsigned_attr("true"));
        assert!(SignParams::from_variable(&var)
            .unwrap()
            .reinterpret(f64::NAN)
            .is_nan());
    }

    #[test]
    fn unsigned_reinterpretation_preserves_64_bit_precision() {
        let uint64_as_signed = typed_var(NcType::UInt64, unsigned_attr("false"));
        let sign = SignParams::from_variable(&uint64_as_signed).unwrap();
        assert_eq!(sign.reinterpret_i128(i128::from(u64::MAX)), -1);
        assert_eq!(
            sign.reinterpret_i128(i128::from(1u64 << 63)),
            i128::from(i64::MIN)
        );

        let int64_as_unsigned = typed_var(NcType::Int64, unsigned_attr("true"));
        let sign = SignParams::from_variable(&int64_as_unsigned).unwrap();
        assert_eq!(sign.reinterpret_i128(-1), i128::from(u64::MAX));
        assert_eq!(
            sign.reinterpret_i128(i128::from(i64::MIN)),
            i128::from(1u64 << 63)
        );
    }

    #[test]
    fn no_unpack_attrs() {
        let var = make_var(vec![]);
        assert!(UnpackParams::from_variable(&var).is_none());
    }

    #[test]
    fn scale_only() {
        let var = make_var(vec![NcAttribute {
            name: "scale_factor".into(),
            value: NcAttrValue::Doubles(vec![0.01]),
        }]);
        let params = UnpackParams::from_variable(&var).unwrap();
        assert_eq!(params.scale_factor, 0.01);
        assert_eq!(params.add_offset, 0.0);
        assert_eq!(params.preferred_dtype, UnpackDtype::Float64);
    }

    #[test]
    fn offset_only() {
        let var = make_var(vec![NcAttribute {
            name: "add_offset".into(),
            value: NcAttrValue::Doubles(vec![273.15]),
        }]);
        let params = UnpackParams::from_variable(&var).unwrap();
        assert_eq!(params.scale_factor, 1.0);
        assert_eq!(params.add_offset, 273.15);
    }

    #[test]
    fn both() {
        let var = make_var(vec![
            NcAttribute {
                name: "scale_factor".into(),
                value: NcAttrValue::Doubles(vec![0.1]),
            },
            NcAttribute {
                name: "add_offset".into(),
                value: NcAttrValue::Doubles(vec![10.0]),
            },
        ]);
        let params = UnpackParams::from_variable(&var).unwrap();
        let mut data = arr1(&[100.0, 200.0, 300.0]).into_dyn();
        params.apply(&mut data);
        assert_eq!(data[[0]], 20.0); // 100 * 0.1 + 10
        assert_eq!(data[[1]], 30.0); // 200 * 0.1 + 10
        assert_eq!(data[[2]], 40.0); // 300 * 0.1 + 10
    }

    #[test]
    fn float32_scale_and_offset_preserve_float32_semantics() {
        let var = typed_var(
            NcType::Short,
            vec![
                NcAttribute {
                    name: "scale_factor".into(),
                    value: NcAttrValue::Floats(vec![0.01_f32]),
                },
                NcAttribute {
                    name: "add_offset".into(),
                    value: NcAttrValue::Floats(vec![0.0_f32]),
                },
            ],
        );
        let params = UnpackParams::try_from_variable(&var).unwrap().unwrap();
        assert_eq!(params.preferred_dtype, UnpackDtype::Float32);

        let expected = 12345.0_f32 * 0.01_f32 + 0.0_f32;
        let mut f64_data = arr1(&[12345.0_f64]).into_dyn();
        params.apply(&mut f64_data);
        assert_eq!((f64_data[[0]] as f32).to_bits(), expected.to_bits());
        assert_eq!(f64_data[[0]], f64::from(expected));

        let mut f32_data = arr1(&[12345.0_f32]).into_dyn();
        params.apply_f32(&mut f32_data);
        assert_eq!(f32_data[[0]].to_bits(), expected.to_bits());
    }

    #[test]
    fn dtype_promotion_matches_cf_xarray_rules() {
        let f32_scale = vec![NcAttribute {
            name: "scale_factor".into(),
            value: NcAttrValue::Floats(vec![0.1]),
        }];
        let f64_scale = vec![NcAttribute {
            name: "scale_factor".into(),
            value: NcAttrValue::Doubles(vec![0.1]),
        }];
        let mixed = vec![
            NcAttribute {
                name: "scale_factor".into(),
                value: NcAttrValue::Floats(vec![0.1]),
            },
            NcAttribute {
                name: "add_offset".into(),
                value: NcAttrValue::Doubles(vec![1.0]),
            },
        ];

        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Byte, f32_scale.clone()))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float32
        );
        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Short, f32_scale.clone()))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float32
        );
        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Short, f64_scale.clone()))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float64
        );
        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Short, mixed))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float64
        );
        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Int, f32_scale))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float64
        );
        assert_eq!(
            UnpackParams::try_from_variable(&typed_var(NcType::Int, f64_scale))
                .unwrap()
                .unwrap()
                .preferred_dtype,
            UnpackDtype::Float64
        );
    }

    #[test]
    fn rejects_multi_element_empty_and_text_scale_attributes() {
        let multi = typed_var(
            NcType::Short,
            vec![NcAttribute {
                name: "scale_factor".into(),
                value: NcAttrValue::Floats(vec![0.1, 0.2]),
            }],
        );
        assert!(UnpackParams::try_from_variable(&multi).is_err());

        let empty = typed_var(
            NcType::Short,
            vec![NcAttribute {
                name: "add_offset".into(),
                value: NcAttrValue::Doubles(vec![]),
            }],
        );
        assert!(UnpackParams::try_from_variable(&empty).is_err());

        let text = typed_var(
            NcType::Short,
            vec![NcAttribute {
                name: "scale_factor".into(),
                value: NcAttrValue::Chars("0.01".into()),
            }],
        );
        assert!(UnpackParams::try_from_variable(&text).is_err());
    }
}
