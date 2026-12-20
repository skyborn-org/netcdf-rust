//! Opt-in satellite radiometric calibration adapter supporting scalar and
//! 1-D per-band `radiance_scales`/`radiance_offsets` and
//! `reflectance_scales`/`reflectance_offsets` attributes.

use ndarray::{ArrayD, ArrayViewMutD, Axis};

use crate::error::{Error, Result};
use crate::masked::ResolvedMaskParams;
use crate::types::NcVariable;
use crate::unpack::{parse_scale_vec_attr, preferred_unpack_dtype, SignParams, UnpackDtype};

/// Vendor radiometric calibration attribute family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationKind {
    Radiance,
    Reflectance,
}

impl CalibrationKind {
    /// Return the `(scale_attr, offset_attr)` attribute names for this calibration family.
    pub fn attr_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Radiance => ("radiance_scales", "radiance_offsets"),
            Self::Reflectance => ("reflectance_scales", "reflectance_offsets"),
        }
    }
}

/// Resolved scalar or 1-D per-band satellite calibration parameters.
///
/// Mirrors the `_Unsigned` reinterpretation, `_FillValue`/`missing_value`/
/// `valid_*` masking, and `f32`/`f64` precision rules of [`crate::unpack`]
/// and [`crate::masked`].
#[derive(Debug, Clone)]
pub struct CalibrationParams {
    pub kind: Option<CalibrationKind>,
    pub scales: Vec<f64>,
    pub offsets: Vec<f64>,
    pub preferred_dtype: UnpackDtype,
    pub sign: Option<SignParams>,
    mask: Option<ResolvedMaskParams>,
}

impl CalibrationParams {
    /// Resolve radiometric calibration attributes for `kind` with default fill masking enabled.
    pub fn resolve(var: &NcVariable, kind: CalibrationKind) -> Result<Option<Self>> {
        Self::resolve_with_options(var, kind, true)
    }

    /// Resolve radiometric calibration attributes for `kind` with explicit `mask_default_fill`.
    pub fn resolve_with_options(
        var: &NcVariable,
        kind: CalibrationKind,
        mask_default_fill: bool,
    ) -> Result<Option<Self>> {
        let (scale_attr, offset_attr) = kind.attr_names();
        Self::resolve_named(var, Some(kind), scale_attr, offset_attr, mask_default_fill)
    }

    /// Resolve a custom `(scale_attr, offset_attr)` calibration attribute pair.
    pub fn resolve_custom(
        var: &NcVariable,
        scale_attr: &str,
        offset_attr: &str,
        mask_default_fill: bool,
    ) -> Result<Option<Self>> {
        Self::resolve_named(var, None, scale_attr, offset_attr, mask_default_fill)
    }

    fn resolve_named(
        var: &NcVariable,
        kind: Option<CalibrationKind>,
        scale_attr: &str,
        offset_attr: &str,
        mask_default_fill: bool,
    ) -> Result<Option<Self>> {
        let raw_scales = parse_scale_vec_attr(var, scale_attr)?;
        let raw_offsets = parse_scale_vec_attr(var, offset_attr)?;
        if raw_scales.is_none() && raw_offsets.is_none() {
            return Ok(None);
        }

        let scale_narrow = raw_scales.as_ref().is_none_or(|(_, n)| *n);
        let offset_narrow = raw_offsets.as_ref().is_none_or(|(_, n)| *n);
        let (scales, offsets) = match (raw_scales, raw_offsets) {
            (Some((s, _)), Some((o, _))) => {
                if s.is_empty() || o.is_empty() {
                    return Err(Error::InvalidData(format!(
                        "calibration attributes '{scale_attr}'/'{offset_attr}' on '{}' must be non-empty",
                        var.name
                    )));
                }
                if s.len() != o.len() {
                    return Err(Error::InvalidData(format!(
                        "calibration length mismatch on '{}': '{scale_attr}' has {}, '{offset_attr}' has {}",
                        var.name,
                        s.len(),
                        o.len()
                    )));
                }
                (s, o)
            }
            (Some((s, _)), None) => {
                if s.is_empty() {
                    return Err(Error::InvalidData(format!(
                        "calibration attribute '{scale_attr}' on '{}' must be non-empty",
                        var.name
                    )));
                }
                let len = s.len();
                (s, vec![0.0; len])
            }
            (None, Some((o, _))) => {
                if o.is_empty() {
                    return Err(Error::InvalidData(format!(
                        "calibration attribute '{offset_attr}' on '{}' must be non-empty",
                        var.name
                    )));
                }
                let len = o.len();
                (vec![1.0; len], o)
            }
            (None, None) => unreachable!(),
        };

        for (label, vals) in [(scale_attr, &scales), (offset_attr, &offsets)] {
            if let Some(bad) = vals.iter().copied().find(|v| !v.is_finite()) {
                return Err(Error::InvalidData(format!(
                    "calibration attribute '{label}' on '{}' contains non-finite value {bad}",
                    var.name
                )));
            }
        }

        let preferred_dtype = preferred_unpack_dtype(&var.dtype, scale_narrow, offset_narrow);
        let sign = SignParams::from_variable(var);
        let mask = ResolvedMaskParams::try_from_variable_for_packing(var, mask_default_fill, true)?;

        Ok(Some(Self {
            kind,
            scales,
            offsets,
            preferred_dtype,
            sign,
            mask,
        }))
    }

    /// Resolve the axis index of `band_dim_name` on `var` and verify its length matches the
    /// calibration vector length.
    pub fn resolve_band_axis(&self, var: &NcVariable, band_dim_name: &str) -> Result<usize> {
        let Some(axis) = var.dimensions.iter().position(|d| d.name == band_dim_name) else {
            return Err(Error::InvalidData(format!(
                "variable '{}' does not have band dimension '{band_dim_name}'",
                var.name
            )));
        };
        let dim_len = usize::try_from(var.dimensions[axis].size).map_err(|_| {
            Error::InvalidData(format!(
                "band dimension '{band_dim_name}' length exceeds usize"
            ))
        })?;
        if dim_len != self.scales.len() {
            return Err(Error::InvalidData(format!(
                "band dimension '{band_dim_name}' length {dim_len} does not match calibration vector length {}",
                self.scales.len()
            )));
        }
        Ok(axis)
    }

    fn validate_axis(&self, shape: &[usize], band_axis: Option<usize>) -> Result<Option<usize>> {
        if self.scales.len() == 1 {
            if let Some(ax) = band_axis {
                if ax >= shape.len() {
                    return Err(Error::InvalidData(format!(
                        "band_axis {ax} out of bounds for rank {}",
                        shape.len()
                    )));
                }
            }
            return Ok(None);
        }
        let Some(ax) = band_axis else {
            return Err(Error::InvalidData(
                "per-band calibration vectors require an explicit band_axis".into(),
            ));
        };
        let Some(&dim_len) = shape.get(ax) else {
            return Err(Error::InvalidData(format!(
                "band_axis {ax} out of bounds for rank {}",
                shape.len()
            )));
        };
        if dim_len != self.scales.len() {
            return Err(Error::InvalidData(format!(
                "data axis {ax} length {dim_len} does not match calibration vector length {}",
                self.scales.len()
            )));
        }
        Ok(Some(ax))
    }

    /// Apply masking, optional `_Unsigned` reinterpretation, and calibration scaling in-place
    /// on an `f64` array.
    pub fn apply_f64(&self, data: &mut ArrayD<f64>, band_axis: Option<usize>) -> Result<()> {
        let resolved_axis = self.validate_axis(data.shape(), band_axis)?;
        let use_f32 = matches!(self.preferred_dtype, UnpackDtype::Float32);
        let sign = self.sign;
        let mask = self.mask.as_ref();
        let single_fill = if sign.is_none() {
            mask.and_then(ResolvedMaskParams::single_scalar_fill_f64)
        } else {
            None
        };

        if let Some(ax) = resolved_axis {
            for (mut lane, (&scale, &offset)) in data
                .axis_iter_mut(Axis(ax))
                .zip(self.scales.iter().zip(self.offsets.iter()))
            {
                apply_lane_f64(&mut lane, scale, offset, use_f32, sign, mask, single_fill);
            }
        } else {
            let mut view = data.view_mut();
            apply_lane_f64(
                &mut view,
                self.scales[0],
                self.offsets[0],
                use_f32,
                sign,
                mask,
                single_fill,
            );
        }
        Ok(())
    }

    /// Apply masking, optional `_Unsigned` reinterpretation, and calibration scaling in-place
    /// on an `f32` array without widening valid scaled arithmetic past `f32`.
    pub fn apply_f32(&self, data: &mut ArrayD<f32>, band_axis: Option<usize>) -> Result<()> {
        let resolved_axis = self.validate_axis(data.shape(), band_axis)?;
        let sign = self.sign;
        let mask = self.mask.as_ref();
        let single_fill_f32 = if sign.is_none() {
            mask.and_then(ResolvedMaskParams::single_scalar_fill_f64)
                .and_then(|f| {
                    let narrow = f as f32;
                    (f64::from(narrow) == f).then_some(narrow)
                })
        } else {
            None
        };

        if let Some(ax) = resolved_axis {
            for (mut lane, (&scale, &offset)) in data
                .axis_iter_mut(Axis(ax))
                .zip(self.scales.iter().zip(self.offsets.iter()))
            {
                apply_lane_f32(
                    &mut lane,
                    scale as f32,
                    offset as f32,
                    sign,
                    mask,
                    single_fill_f32,
                );
            }
        } else {
            let mut view = data.view_mut();
            apply_lane_f32(
                &mut view,
                self.scales[0] as f32,
                self.offsets[0] as f32,
                sign,
                mask,
                single_fill_f32,
            );
        }
        Ok(())
    }
}

fn for_each_slice_mut<T>(view: &mut ArrayViewMutD<'_, T>, mut on_slice: impl FnMut(&mut [T])) {
    if let Some(slice) = view.as_slice_memory_order_mut() {
        on_slice(slice);
        return;
    }
    if view.ndim() >= 1 {
        let last = view.ndim() - 1;
        for mut row in view.lanes_mut(Axis(last)) {
            if let Some(slice) = row.as_slice_mut() {
                on_slice(slice);
            } else {
                for slot in row.iter_mut() {
                    on_slice(std::slice::from_mut(slot));
                }
            }
        }
        return;
    }
    for slot in view.iter_mut() {
        on_slice(std::slice::from_mut(slot));
    }
}

fn apply_masked_f64<const USE_F32: bool>(
    slice: &mut [f64],
    scale: f64,
    offset: f64,
    is_identity: bool,
    sign: Option<SignParams>,
    mask: Option<&ResolvedMaskParams>,
    check_unpacked: bool,
) {
    let scale_f32 = scale as f32;
    let offset_f32 = offset as f32;
    for slot in slice.iter_mut() {
        let mut v = *slot;
        if v.is_nan() {
            continue;
        }
        if let Some(s) = sign {
            v = s.reinterpret(v);
        }
        if let Some(m) = mask {
            if m.masks_f64(v) {
                *slot = f64::NAN;
                continue;
            }
        }
        if !is_identity {
            v = if USE_F32 {
                f64::from((v as f32) * scale_f32 + offset_f32)
            } else {
                v * scale + offset
            };
        }
        if check_unpacked && mask.is_some_and(|m| m.masks_unpacked(v)) {
            *slot = f64::NAN;
        } else {
            *slot = v;
        }
    }
}

fn apply_lane_f64(
    lane: &mut ArrayViewMutD<'_, f64>,
    scale: f64,
    offset: f64,
    use_f32: bool,
    sign: Option<SignParams>,
    mask: Option<&ResolvedMaskParams>,
    single_fill: Option<f64>,
) {
    let is_identity = scale == 1.0 && offset == 0.0;
    let scale_f32 = scale as f32;
    let offset_f32 = offset as f32;

    if sign.is_none() && mask.is_none() {
        if is_identity {
            return;
        }
        if use_f32 {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    *slot = f64::from((*slot as f32) * scale_f32 + offset_f32);
                }
            });
        } else {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    *slot = (*slot) * scale + offset;
                }
            });
        }
        return;
    }

    if let Some(fill) = single_fill {
        if is_identity {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    if *slot == fill {
                        *slot = f64::NAN;
                    }
                }
            });
        } else if use_f32 {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    let v = *slot;
                    *slot = if v == fill {
                        f64::NAN
                    } else {
                        f64::from((v as f32) * scale_f32 + offset_f32)
                    };
                }
            });
        } else {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    let v = *slot;
                    *slot = if v == fill {
                        f64::NAN
                    } else {
                        v * scale + offset
                    };
                }
            });
        }
        return;
    }

    let has_unpacked_bounds = mask.is_some_and(ResolvedMaskParams::has_unpacked_bounds);
    if use_f32 {
        for_each_slice_mut(lane, |slice| {
            apply_masked_f64::<true>(
                slice,
                scale,
                offset,
                is_identity,
                sign,
                mask,
                has_unpacked_bounds,
            );
        });
    } else {
        for_each_slice_mut(lane, |slice| {
            apply_masked_f64::<false>(
                slice,
                scale,
                offset,
                is_identity,
                sign,
                mask,
                has_unpacked_bounds,
            );
        });
    }
}

fn apply_lane_f32(
    lane: &mut ArrayViewMutD<'_, f32>,
    scale: f32,
    offset: f32,
    sign: Option<SignParams>,
    mask: Option<&ResolvedMaskParams>,
    single_fill: Option<f32>,
) {
    let is_identity = scale == 1.0 && offset == 0.0;
    if sign.is_none() && mask.is_none() {
        if is_identity {
            return;
        }
        for_each_slice_mut(lane, |slice| {
            for slot in slice.iter_mut() {
                *slot = (*slot) * scale + offset;
            }
        });
        return;
    }

    if let Some(fill) = single_fill {
        if is_identity {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    if *slot == fill {
                        *slot = f32::NAN;
                    }
                }
            });
        } else {
            for_each_slice_mut(lane, |slice| {
                for slot in slice.iter_mut() {
                    let v = *slot;
                    *slot = if v == fill {
                        f32::NAN
                    } else {
                        v * scale + offset
                    };
                }
            });
        }
        return;
    }

    let has_unpacked_bounds = mask.is_some_and(ResolvedMaskParams::has_unpacked_bounds);
    for_each_slice_mut(lane, |slice| {
        for slot in slice.iter_mut() {
            let raw = *slot;
            if raw.is_nan() {
                continue;
            }
            let mut wide = f64::from(raw);
            if let Some(s) = sign {
                wide = s.reinterpret(wide);
            }
            if let Some(m) = mask {
                if m.masks_f64(wide) {
                    *slot = f32::NAN;
                    continue;
                }
            }
            let out = if is_identity {
                wide as f32
            } else {
                (wide as f32) * scale + offset
            };
            if has_unpacked_bounds && mask.is_some_and(|m| m.masks_unpacked(f64::from(out))) {
                *slot = f32::NAN;
            } else {
                *slot = out;
            }
        }
    });
}
