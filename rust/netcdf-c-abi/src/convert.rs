//! Checked numeric conversions matching `<netcdf.h>` `NC_ERANGE` semantics.

/// Trait for converting numeric values to a target C numeric type while
/// reporting whether any value fell outside the target type's representable range.
pub trait NcCastFrom: Copy {
    fn cast_from_i8(v: i8) -> (Self, bool);
    fn cast_from_u8(v: u8) -> (Self, bool);
    fn cast_from_i16(v: i16) -> (Self, bool);
    fn cast_from_u16(v: u16) -> (Self, bool);
    fn cast_from_i32(v: i32) -> (Self, bool);
    fn cast_from_u32(v: u32) -> (Self, bool);
    fn cast_from_i64(v: i64) -> (Self, bool);
    fn cast_from_u64(v: u64) -> (Self, bool);
    fn cast_from_f32(v: f32) -> (Self, bool);
    fn cast_from_f64(v: f64) -> (Self, bool);
}

#[inline]
fn i128_to_signed<T>(v: i128, min: i128, max: i128, convert: impl FnOnce(i128) -> T) -> (T, bool) {
    if v < min {
        (convert(min), true)
    } else if v > max {
        (convert(max), true)
    } else {
        (convert(v), false)
    }
}

#[inline]
fn f64_to_int<T>(
    v: f64,
    min: i128,
    max: i128,
    zero: T,
    convert: impl FnOnce(i128) -> T,
) -> (T, bool) {
    if v.is_nan() {
        return (zero, true);
    }
    let min_f = min as f64;
    // Use strict `>=` against the exact power-of-two upper bound for signed 64-bit
    // and unsigned 64-bit ceilings so values rounding to `2^63` or `2^64` report `NC_ERANGE`.
    let upper_excl = if max == i64::MAX as i128 {
        9_223_372_036_854_775_808.0_f64
    } else if max == u64::MAX as i128 {
        18_446_744_073_709_551_616.0_f64
    } else {
        (max + 1) as f64
    };
    if v < min_f {
        return (convert(min), true);
    }
    if v >= upper_excl {
        return (convert(max), true);
    }
    let trunc = v.trunc();
    if trunc < min_f {
        (convert(min), true)
    } else if trunc >= upper_excl {
        (convert(max), true)
    } else {
        (convert(trunc as i128), false)
    }
}

macro_rules! impl_int_cast_from {
    ($dst:ty) => {
        impl NcCastFrom for $dst {
            #[inline]
            fn cast_from_i8(v: i8) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_u8(v: u8) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_i16(v: i16) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_u16(v: u16) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_i32(v: i32) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_u32(v: u32) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_i64(v: i64) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_u64(v: u64) -> (Self, bool) {
                i128_to_signed(v as i128, <$dst>::MIN as i128, <$dst>::MAX as i128, |x| {
                    x as $dst
                })
            }
            #[inline]
            fn cast_from_f32(v: f32) -> (Self, bool) {
                f64_to_int(
                    f64::from(v),
                    <$dst>::MIN as i128,
                    <$dst>::MAX as i128,
                    0,
                    |x| x as $dst,
                )
            }
            #[inline]
            fn cast_from_f64(v: f64) -> (Self, bool) {
                f64_to_int(v, <$dst>::MIN as i128, <$dst>::MAX as i128, 0, |x| {
                    x as $dst
                })
            }
        }
    };
}

impl_int_cast_from!(i8);
impl_int_cast_from!(u8);
impl_int_cast_from!(i16);
impl_int_cast_from!(u16);
impl_int_cast_from!(i32);
impl_int_cast_from!(u32);
impl_int_cast_from!(i64);
impl_int_cast_from!(u64);

impl NcCastFrom for f32 {
    #[inline]
    fn cast_from_i8(v: i8) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_u8(v: u8) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_i16(v: i16) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_u16(v: u16) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_i32(v: i32) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_u32(v: u32) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_i64(v: i64) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_u64(v: u64) -> (Self, bool) {
        (v as f32, false)
    }
    #[inline]
    fn cast_from_f32(v: f32) -> (Self, bool) {
        (v, false)
    }
    #[inline]
    fn cast_from_f64(v: f64) -> (Self, bool) {
        if v.is_finite() && v.abs() > f64::from(f32::MAX) {
            (
                if v.is_sign_negative() {
                    -f32::MAX
                } else {
                    f32::MAX
                },
                true,
            )
        } else {
            (v as f32, false)
        }
    }
}

impl NcCastFrom for f64 {
    #[inline]
    fn cast_from_i8(v: i8) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_u8(v: u8) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_i16(v: i16) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_u16(v: u16) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_i32(v: i32) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_u32(v: u32) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_i64(v: i64) -> (Self, bool) {
        (v as f64, false)
    }
    #[inline]
    fn cast_from_u64(v: u64) -> (Self, bool) {
        (v as f64, false)
    }
    #[inline]
    fn cast_from_f32(v: f32) -> (Self, bool) {
        (f64::from(v), false)
    }
    #[inline]
    fn cast_from_f64(v: f64) -> (Self, bool) {
        (v, false)
    }
}

/// Convert a slice of source numeric elements into `dst`, returning `true` if any
/// value triggered `NC_ERANGE`.
pub fn convert_slice<S: Copy, D: NcCastFrom>(
    src: &[S],
    dst: &mut [D],
    cast: impl Fn(S) -> (D, bool),
) -> bool {
    let mut range_error = false;
    for (out, &val) in dst.iter_mut().zip(src.iter()) {
        let (converted, overflow) = cast(val);
        *out = converted;
        range_error |= overflow;
    }
    range_error
}

/// Convert a native numeric `NcAttrValue` into `dst`, returning `Err(NC_ECHAR)` /
/// `Err(NC_EBADTYPE)` for non-numeric attributes or `Ok(range_error)` on success.
pub fn convert_attr_numeric<D: NcCastFrom>(
    value: &netcdf_core::NcAttrValue,
    dst: &mut [D],
) -> Result<bool, std::ffi::c_int> {
    use netcdf_core::NcAttrValue;
    match value {
        NcAttrValue::Bytes(v) => Ok(convert_slice(v, dst, D::cast_from_i8)),
        NcAttrValue::UBytes(v) => Ok(convert_slice(v, dst, D::cast_from_u8)),
        NcAttrValue::Shorts(v) => Ok(convert_slice(v, dst, D::cast_from_i16)),
        NcAttrValue::UShorts(v) => Ok(convert_slice(v, dst, D::cast_from_u16)),
        NcAttrValue::Ints(v) => Ok(convert_slice(v, dst, D::cast_from_i32)),
        NcAttrValue::UInts(v) => Ok(convert_slice(v, dst, D::cast_from_u32)),
        NcAttrValue::Int64s(v) => Ok(convert_slice(v, dst, D::cast_from_i64)),
        NcAttrValue::UInt64s(v) => Ok(convert_slice(v, dst, D::cast_from_u64)),
        NcAttrValue::Floats(v) => Ok(convert_slice(v, dst, D::cast_from_f32)),
        NcAttrValue::Doubles(v) => Ok(convert_slice(v, dst, D::cast_from_f64)),
        NcAttrValue::Chars(_) => Err(crate::constants::NC_ECHAR),
        NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => {
            Err(crate::constants::NC_EBADTYPE)
        }
    }
}

/// Source-side adapter enabling checked conversions from a statically known
/// C numeric type into a dynamically dispatched destination type.
pub trait NcCastSource: Copy {
    fn cast_to<D: NcCastFrom>(self) -> (D, bool);
}

macro_rules! impl_cast_source {
    ($src:ty, $method:ident) => {
        impl NcCastSource for $src {
            #[inline]
            fn cast_to<D: NcCastFrom>(self) -> (D, bool) {
                D::$method(self)
            }
        }
    };
}

impl_cast_source!(i8, cast_from_i8);
impl_cast_source!(u8, cast_from_u8);
impl_cast_source!(i16, cast_from_i16);
impl_cast_source!(u16, cast_from_u16);
impl_cast_source!(i32, cast_from_i32);
impl_cast_source!(u32, cast_from_u32);
impl_cast_source!(i64, cast_from_i64);
impl_cast_source!(u64, cast_from_u64);
impl_cast_source!(f32, cast_from_f32);
impl_cast_source!(f64, cast_from_f64);

/// Convert a source numeric slice into a newly allocated destination vector,
/// returning `true` if any element triggered `NC_ERANGE`.
pub fn convert_to_vec<S: NcCastSource, D: NcCastFrom>(src: &[S]) -> (Vec<D>, bool) {
    let mut dst = Vec::with_capacity(src.len());
    let mut range_error = false;
    for &val in src {
        let (converted, overflow) = val.cast_to::<D>();
        dst.push(converted);
        range_error |= overflow;
    }
    (dst, range_error)
}
