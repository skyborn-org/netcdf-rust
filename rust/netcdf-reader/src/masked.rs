//! _FillValue / missing_value masking for NetCDF variables.
//!
//! Replaces fill/missing values with NaN according to CF conventions.
//! Checks `_FillValue`, `missing_value`, `valid_min`, `valid_max`, and `valid_range`.
//! When `_FillValue` is absent, the type's NetCDF default fill value (`NC_FILL_*`)
//! is applied by default (matching libnetcdf and netCDF4-python), except for
//! `NC_BYTE` (`i1`), `NC_CHAR`, and `NC_STRING`.

use std::cmp::Ordering;

use ndarray::ArrayD;
use netcdf_core::{
    NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};

use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcType, NcVariable};
use crate::unpack::SignParams;

/// Exact scalar used for masking comparisons in both integer and float domains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MaskScalar {
    Int(i128),
    Float(f64),
}

impl MaskScalar {
    pub(crate) fn as_f64_lossy(self) -> f64 {
        match self {
            MaskScalar::Int(v) => v as f64,
            MaskScalar::Float(v) => v,
        }
    }

    pub(crate) fn is_nan(self) -> bool {
        matches!(self, MaskScalar::Float(v) if v.is_nan())
    }
}

fn cmp_i128_f64(x: i128, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if f == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    // `-2^127` is exact in f64; `i128::MAX` rounds up to `+2^127`.
    let min_f = i128::MIN as f64;
    let upper_excl = -min_f;
    if f < min_f {
        return Some(Ordering::Greater);
    }
    if f >= upper_excl {
        return Some(Ordering::Less);
    }
    let truncated = f.trunc() as i128;
    let frac = f.fract();
    if frac == 0.0 {
        Some(x.cmp(&truncated))
    } else if f > 0.0 {
        Some(if x <= truncated {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    } else {
        Some(if x >= truncated {
            Ordering::Greater
        } else {
            Ordering::Less
        })
    }
}

pub(crate) fn cmp_mask_scalar(lhs: MaskScalar, rhs: MaskScalar) -> Option<Ordering> {
    match (lhs, rhs) {
        (MaskScalar::Int(a), MaskScalar::Int(b)) => Some(a.cmp(&b)),
        (MaskScalar::Int(a), MaskScalar::Float(b)) => cmp_i128_f64(a, b),
        (MaskScalar::Float(a), MaskScalar::Int(b)) => cmp_i128_f64(b, a).map(Ordering::reverse),
        (MaskScalar::Float(a), MaskScalar::Float(b)) => a.partial_cmp(&b),
    }
}

fn default_fill_scalar(dtype: &NcType) -> Option<MaskScalar> {
    match dtype {
        NcType::Short => Some(MaskScalar::Int(i128::from(NC_FILL_SHORT))),
        NcType::Int => Some(MaskScalar::Int(i128::from(NC_FILL_INT))),
        NcType::Int64 => Some(MaskScalar::Int(i128::from(NC_FILL_INT64))),
        NcType::UByte => Some(MaskScalar::Int(i128::from(NC_FILL_UBYTE))),
        NcType::UShort => Some(MaskScalar::Int(i128::from(NC_FILL_USHORT))),
        NcType::UInt => Some(MaskScalar::Int(i128::from(NC_FILL_UINT))),
        NcType::UInt64 => Some(MaskScalar::Int(i128::from(NC_FILL_UINT64))),
        NcType::Float => Some(MaskScalar::Float(f64::from(NC_FILL_FLOAT))),
        NcType::Double => Some(MaskScalar::Float(NC_FILL_DOUBLE)),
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

pub(crate) fn is_integer_dtype(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
    )
}

pub(crate) fn is_wider_float_than(attr_dtype: &NcType, var_dtype: &NcType) -> bool {
    (is_integer_dtype(var_dtype) && matches!(attr_dtype, NcType::Float | NcType::Double))
        || (*var_dtype == NcType::Float && *attr_dtype == NcType::Double)
}

pub(crate) fn mask_scalars_from_attr_value(val: &NcAttrValue) -> Option<(NcType, Vec<MaskScalar>)> {
    let pair = match val {
        NcAttrValue::Bytes(v) => (
            NcType::Byte,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::UBytes(v) => (
            NcType::UByte,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::Shorts(v) => (
            NcType::Short,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::UShorts(v) => (
            NcType::UShort,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::Ints(v) => (
            NcType::Int,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::UInts(v) => (
            NcType::UInt,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::Int64s(v) => (
            NcType::Int64,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::UInt64s(v) => (
            NcType::UInt64,
            v.iter().map(|&x| MaskScalar::Int(i128::from(x))).collect(),
        ),
        NcAttrValue::Floats(v) => (
            NcType::Float,
            v.iter().map(|&x| MaskScalar::Float(f64::from(x))).collect(),
        ),
        NcAttrValue::Doubles(v) => (
            NcType::Double,
            v.iter().copied().map(MaskScalar::Float).collect(),
        ),
        NcAttrValue::Chars(_) | NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => {
            return None;
        }
    };
    Some(pair)
}

fn parse_mask_attr(var: &NcVariable, name: &str) -> Result<Option<(NcType, Vec<MaskScalar>)>> {
    let Some(attr) = var.attribute(name) else {
        return Ok(None);
    };
    let Some(pair) = mask_scalars_from_attr_value(&attr.value) else {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' on variable '{}' must be numeric",
            var.name
        )));
    };
    Ok(Some(pair))
}

fn parse_scalar_mask_attr(var: &NcVariable, name: &str) -> Result<Option<(NcType, MaskScalar)>> {
    let Some((dtype, values)) = parse_mask_attr(var, name)? else {
        return Ok(None);
    };
    if values.len() != 1 {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' on variable '{}' must have length 1, got {}",
            var.name,
            values.len()
        )));
    }
    Ok(Some((dtype, values[0])))
}

pub(crate) fn normalize_stored_scalar(
    raw: MaskScalar,
    var_dtype: &NcType,
    sign: Option<SignParams>,
) -> MaskScalar {
    if *var_dtype == NcType::Float {
        return MaskScalar::Float(f64::from(raw.as_f64_lossy() as f32));
    }
    if is_integer_dtype(var_dtype) {
        if let Some(sign) = sign {
            return match raw {
                MaskScalar::Int(v) => MaskScalar::Int(sign.reinterpret_i128(v)),
                MaskScalar::Float(f)
                    if f.is_finite()
                        && f.fract() == 0.0
                        && f >= i128::MIN as f64
                        && f < -(i128::MIN as f64) =>
                {
                    MaskScalar::Int(sign.reinterpret_i128(f as i128))
                }
                other => other,
            };
        }
    }
    raw
}

/// Exact CF masking parameters retaining native integer precision and
/// distinguishing packed vs unpacked `valid_*` bounds.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedMaskParams {
    fill_value: Option<MaskScalar>,
    missing_values: Vec<MaskScalar>,
    packed_valid_min: Option<MaskScalar>,
    packed_valid_max: Option<MaskScalar>,
    unpacked_valid_min: Option<f64>,
    unpacked_valid_max: Option<f64>,
}

impl ResolvedMaskParams {
    pub(crate) fn try_from_variable_with_options(
        var: &NcVariable,
        mask_default_fill: bool,
    ) -> Result<Option<Self>> {
        let has_packing =
            var.attribute("scale_factor").is_some() || var.attribute("add_offset").is_some();
        Self::try_from_variable_for_packing(var, mask_default_fill, has_packing)
    }

    pub(crate) fn try_from_variable_for_packing(
        var: &NcVariable,
        mask_default_fill: bool,
        has_packing: bool,
    ) -> Result<Option<Self>> {
        let sign = SignParams::from_variable(var);

        let fill_value = if let Some((_, raw)) = parse_scalar_mask_attr(var, "_FillValue")? {
            Some(normalize_stored_scalar(raw, &var.dtype, sign))
        } else if mask_default_fill && !sign.is_some_and(|s| s.is_to_unsigned()) {
            // Match netCDF4-python: signed variables carrying `_Unsigned = "true"`
            // without an explicit `_FillValue` do not mask the signed `NC_FILL_*` bit pattern.
            default_fill_scalar(&var.dtype)
        } else {
            None
        };

        let missing_values = match parse_mask_attr(var, "missing_value")? {
            Some((_, vals)) => vals
                .into_iter()
                .map(|raw| normalize_stored_scalar(raw, &var.dtype, sign))
                .collect(),
            None => Vec::new(),
        };

        let mut packed_valid_min = None;
        let mut packed_valid_max = None;
        let mut unpacked_valid_min = None;
        let mut unpacked_valid_max = None;

        if let Some((attr_dtype, range)) = parse_mask_attr(var, "valid_range")? {
            if range.len() != 2 {
                return Err(Error::InvalidData(format!(
                    "attribute 'valid_range' on variable '{}' must have length 2, got {}",
                    var.name,
                    range.len()
                )));
            }
            if range[0].is_nan() || range[1].is_nan() {
                return Err(Error::InvalidData(format!(
                    "attribute 'valid_range' on variable '{}' must not contain NaN",
                    var.name
                )));
            }
            if has_packing && is_wider_float_than(&attr_dtype, &var.dtype) {
                let vmin = range[0].as_f64_lossy();
                let vmax = range[1].as_f64_lossy();
                if vmin > vmax {
                    return Err(Error::InvalidData(format!(
                        "attribute 'valid_range' on variable '{}' is inverted ({vmin} > {vmax})",
                        var.name
                    )));
                }
                unpacked_valid_min = Some(vmin);
                unpacked_valid_max = Some(vmax);
            } else {
                let vmin = normalize_stored_scalar(range[0], &var.dtype, sign);
                let vmax = normalize_stored_scalar(range[1], &var.dtype, sign);
                if cmp_mask_scalar(vmin, vmax) == Some(Ordering::Greater) {
                    return Err(Error::InvalidData(format!(
                        "attribute 'valid_range' on variable '{}' is inverted",
                        var.name
                    )));
                }
                packed_valid_min = Some(vmin);
                packed_valid_max = Some(vmax);
            }
        } else {
            if let Some((attr_dtype, raw)) = parse_scalar_mask_attr(var, "valid_min")? {
                if raw.is_nan() {
                    return Err(Error::InvalidData(format!(
                        "attribute 'valid_min' on variable '{}' must not be NaN",
                        var.name
                    )));
                }
                if has_packing && is_wider_float_than(&attr_dtype, &var.dtype) {
                    unpacked_valid_min = Some(raw.as_f64_lossy());
                } else {
                    packed_valid_min = Some(normalize_stored_scalar(raw, &var.dtype, sign));
                }
            }
            if let Some((attr_dtype, raw)) = parse_scalar_mask_attr(var, "valid_max")? {
                if raw.is_nan() {
                    return Err(Error::InvalidData(format!(
                        "attribute 'valid_max' on variable '{}' must not be NaN",
                        var.name
                    )));
                }
                if has_packing && is_wider_float_than(&attr_dtype, &var.dtype) {
                    unpacked_valid_max = Some(raw.as_f64_lossy());
                } else {
                    packed_valid_max = Some(normalize_stored_scalar(raw, &var.dtype, sign));
                }
            }
        }

        if fill_value.is_none()
            && missing_values.is_empty()
            && packed_valid_min.is_none()
            && packed_valid_max.is_none()
            && unpacked_valid_min.is_none()
            && unpacked_valid_max.is_none()
        {
            return Ok(None);
        }

        Ok(Some(ResolvedMaskParams {
            fill_value,
            missing_values,
            packed_valid_min,
            packed_valid_max,
            unpacked_valid_min,
            unpacked_valid_max,
        }))
    }

    pub(crate) fn has_unpacked_bounds(&self) -> bool {
        self.unpacked_valid_min.is_some() || self.unpacked_valid_max.is_some()
    }

    /// Return the exact `f64` value when masking consists solely of one finite
    /// scalar `_FillValue` (no `missing_value` vector or `valid_*` bounds).
    #[cfg(feature = "cf")]
    pub(crate) fn single_scalar_fill_f64(&self) -> Option<f64> {
        if !self.missing_values.is_empty()
            || self.packed_valid_min.is_some()
            || self.packed_valid_max.is_some()
            || self.unpacked_valid_min.is_some()
            || self.unpacked_valid_max.is_some()
        {
            return None;
        }
        match self.fill_value? {
            MaskScalar::Int(v) => {
                // Exact only for integers representable without rounding in f64 (|v| <= 2^53).
                const EXACT_INT_LIMIT: i128 = 1i128 << f64::MANTISSA_DIGITS;
                (-EXACT_INT_LIMIT..=EXACT_INT_LIMIT)
                    .contains(&v)
                    .then_some(v as f64)
            }
            MaskScalar::Float(f) if f.is_finite() => Some(f),
            MaskScalar::Float(_) => None,
        }
    }

    pub(crate) fn masks_scalar(&self, value: MaskScalar) -> bool {
        self.fill_value
            .is_some_and(|fill| cmp_mask_scalar(value, fill) == Some(Ordering::Equal))
            || self
                .missing_values
                .iter()
                .any(|&miss| cmp_mask_scalar(value, miss) == Some(Ordering::Equal))
            || self
                .packed_valid_min
                .is_some_and(|vmin| cmp_mask_scalar(value, vmin) == Some(Ordering::Less))
            || self
                .packed_valid_max
                .is_some_and(|vmax| cmp_mask_scalar(value, vmax) == Some(Ordering::Greater))
    }

    pub(crate) fn masks_i128(&self, value: i128) -> bool {
        self.masks_scalar(MaskScalar::Int(value))
    }

    pub(crate) fn masks_f64(&self, value: f64) -> bool {
        self.masks_scalar(MaskScalar::Float(value))
    }

    pub(crate) fn masks_unpacked(&self, value: f64) -> bool {
        self.unpacked_valid_min.is_some_and(|vmin| value < vmin)
            || self.unpacked_valid_max.is_some_and(|vmax| value > vmax)
    }

    /// Return `Some(None)` for no active mask, `Some(Some(fill))` for a single
    /// integer `_FillValue` mask with no secondary bounds, or `None` otherwise.
    #[cfg(feature = "netcdf4")]
    pub(crate) fn single_fill_i128(&self) -> Option<Option<i128>> {
        if !self.missing_values.is_empty()
            || self.packed_valid_min.is_some()
            || self.packed_valid_max.is_some()
            || self.unpacked_valid_min.is_some()
            || self.unpacked_valid_max.is_some()
        {
            return None;
        }
        match self.fill_value {
            None => Some(None),
            Some(MaskScalar::Int(v)) => Some(Some(v)),
            Some(MaskScalar::Float(_)) => None,
        }
    }

    /// Return `Some(None)` for no active mask, `Some(Some(fill))` for a single
    /// floating-point `_FillValue` mask with no secondary bounds, or `None` otherwise.
    #[cfg(feature = "netcdf4")]
    pub(crate) fn single_fill_f64(&self) -> Option<Option<f64>> {
        if !self.missing_values.is_empty()
            || self.packed_valid_min.is_some()
            || self.packed_valid_max.is_some()
            || self.unpacked_valid_min.is_some()
            || self.unpacked_valid_max.is_some()
        {
            return None;
        }
        match self.fill_value {
            None => Some(None),
            Some(MaskScalar::Float(v)) => Some(Some(v)),
            Some(MaskScalar::Int(_)) => None,
        }
    }

    fn to_public(&self) -> MaskParams {
        MaskParams {
            fill_value: self.fill_value.map(MaskScalar::as_f64_lossy),
            missing_values: self
                .missing_values
                .iter()
                .copied()
                .map(MaskScalar::as_f64_lossy)
                .collect(),
            valid_min: self
                .packed_valid_min
                .map(MaskScalar::as_f64_lossy)
                .or(self.unpacked_valid_min),
            valid_max: self
                .packed_valid_max
                .map(MaskScalar::as_f64_lossy)
                .or(self.unpacked_valid_max),
        }
    }
}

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
    /// Extract and validate masking parameters from a variable's attributes,
    /// rejecting malformed multi-element, empty, non-numeric, inverted, or
    /// `NaN` range metadata.
    pub fn try_from_variable(var: &NcVariable) -> Result<Option<Self>> {
        Self::try_from_variable_with_options(var, true)
    }

    /// Extract and validate masking parameters with explicit control over
    /// implicit default fill masking (`mask_default_fill`).
    pub fn try_from_variable_with_options(
        var: &NcVariable,
        mask_default_fill: bool,
    ) -> Result<Option<Self>> {
        Ok(
            ResolvedMaskParams::try_from_variable_with_options(var, mask_default_fill)?
                .map(|resolved| resolved.to_public()),
        )
    }

    /// Extract masking parameters from a variable's attributes, applying the
    /// type's NetCDF default fill value when `_FillValue` is absent (excluding
    /// `NC_BYTE`, `NC_CHAR`, `NC_STRING`, and signed variables with
    /// `_Unsigned = "true"`).
    ///
    /// Prefer [`MaskParams::try_from_variable`] when malformed attributes
    /// should return an error instead of `None`.
    pub fn from_variable(var: &NcVariable) -> Option<Self> {
        Self::from_variable_with_options(var, true)
    }

    /// Extract masking parameters with explicit control over implicit default
    /// fill masking (`mask_default_fill`).
    pub fn from_variable_with_options(var: &NcVariable, mask_default_fill: bool) -> Option<Self> {
        Self::try_from_variable_with_options(var, mask_default_fill)
            .ok()
            .flatten()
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
    fn unsigned_short_without_explicit_fill_does_not_mask_default_fill() {
        let var = make_var_typed(
            NcType::Short,
            vec![NcAttribute {
                name: "_Unsigned".into(),
                value: NcAttrValue::Chars("true".into()),
            }],
        );
        // Matches netCDF4-python 1.7.4 and xarray: [1, -32767, -1] stays unmasked
        // as [1, 32769, 65535] when no explicit `_FillValue` is present.
        assert!(MaskParams::try_from_variable(&var).unwrap().is_none());
    }

    #[test]
    fn rejects_malformed_fill_and_valid_range_attributes() {
        let multi_fill = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Floats(vec![1.0, 2.0]),
        }]);
        assert!(MaskParams::try_from_variable(&multi_fill).is_err());

        let empty_fill = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Doubles(vec![]),
        }]);
        assert!(MaskParams::try_from_variable(&empty_fill).is_err());

        let text_fill = make_var(vec![NcAttribute {
            name: "_FillValue".into(),
            value: NcAttrValue::Chars("-999".into()),
        }]);
        assert!(MaskParams::try_from_variable(&text_fill).is_err());

        let short_range = make_var(vec![
            NcAttribute {
                name: "valid_range".into(),
                value: NcAttrValue::Doubles(vec![0.0]),
            },
            NcAttribute {
                name: "valid_min".into(),
                value: NcAttrValue::Doubles(vec![1.0]),
            },
        ]);
        assert!(MaskParams::try_from_variable(&short_range).is_err());

        let inverted_range = make_var(vec![NcAttribute {
            name: "valid_range".into(),
            value: NcAttrValue::Doubles(vec![10.0, 2.0]),
        }]);
        assert!(MaskParams::try_from_variable(&inverted_range).is_err());

        let nan_range = make_var(vec![NcAttribute {
            name: "valid_range".into(),
            value: NcAttrValue::Doubles(vec![f64::NAN, 10.0]),
        }]);
        assert!(MaskParams::try_from_variable(&nan_range).is_err());

        let long_range = make_var(vec![NcAttribute {
            name: "valid_range".into(),
            value: NcAttrValue::Doubles(vec![0.0, 1.0, 2.0]),
        }]);
        assert!(MaskParams::try_from_variable(&long_range).is_err());
    }

    #[test]
    fn int64_and_uint64_masking_preserves_adjacent_values() {
        let i64_var = make_var_typed(NcType::Int64, vec![]);
        let i64_mask = ResolvedMaskParams::try_from_variable_with_options(&i64_var, true)
            .unwrap()
            .unwrap();
        assert!(!i64_mask.masks_i128(i128::from(i64::MIN)));
        assert!(i64_mask.masks_i128(i128::from(NC_FILL_INT64)));
        assert!(!i64_mask.masks_i128(i128::from(i64::MIN + 512)));

        let u64_var = make_var_typed(NcType::UInt64, vec![]);
        let u64_mask = ResolvedMaskParams::try_from_variable_with_options(&u64_var, true)
            .unwrap()
            .unwrap();
        assert!(!u64_mask.masks_i128(i128::from(u64::MAX)));
        assert!(u64_mask.masks_i128(i128::from(NC_FILL_UINT64)));
        assert!(!u64_mask.masks_i128(i128::from(u64::MAX - 1023)));
    }

    #[test]
    fn packed_valid_range_distinguishes_stored_and_unpacked_domains() {
        let unpacked_bounds = make_var_typed(
            NcType::Short,
            vec![
                NcAttribute {
                    name: "scale_factor".into(),
                    value: NcAttrValue::Floats(vec![0.01]),
                },
                NcAttribute {
                    name: "valid_range".into(),
                    value: NcAttrValue::Floats(vec![0.0, 1.5]),
                },
            ],
        );
        let mask = ResolvedMaskParams::try_from_variable_with_options(&unpacked_bounds, false)
            .unwrap()
            .unwrap();
        assert!(mask.has_unpacked_bounds());
        assert!(!mask.masks_i128(100));
        assert!(!mask.masks_unpacked(1.0));
        assert!(mask.masks_unpacked(2.0));

        let packed_bounds = make_var_typed(
            NcType::Short,
            vec![
                NcAttribute {
                    name: "scale_factor".into(),
                    value: NcAttrValue::Floats(vec![0.01]),
                },
                NcAttribute {
                    name: "valid_range".into(),
                    value: NcAttrValue::Shorts(vec![0, 150]),
                },
            ],
        );
        let mask = ResolvedMaskParams::try_from_variable_with_options(&packed_bounds, false)
            .unwrap()
            .unwrap();
        assert!(!mask.has_unpacked_bounds());
        assert!(!mask.masks_i128(100));
        assert!(mask.masks_i128(200));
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
