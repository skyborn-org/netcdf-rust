//! Element-level comparison primitives, IEEE-754 ULP distance, fill masks,
//! and compensated error-summary statistics (`ncdiff` + `nccmp`).

use crate::diff::{DiffOptions, DiffSample, MismatchReason, VariableDiffStats};
use crate::masked::ResolvedMaskParams;
use crate::types::{NcAttrValue, NcType, NcVariable};
#[cfg(feature = "netcdf4")]
use crate::user_defined::NcValue;

/// Outcome of comparing a single pair of values.
#[derive(Debug, Clone)]
pub(crate) struct ElementOutcome {
    pub(crate) mismatch: Option<MismatchReason>,
    pub(crate) signed_diff: Option<f64>,
    pub(crate) abs_diff: Option<f64>,
    pub(crate) rel_diff: Option<f64>,
    pub(crate) ulp: Option<u64>,
    pub(crate) exact_int_abs: Option<u128>,
    pub(crate) is_fill_mismatch: bool,
    pub(crate) is_nan_mismatch: bool,
    pub(crate) is_inf_mismatch: bool,
    pub(crate) is_mask_mismatch: bool,
}

impl ElementOutcome {
    fn equal() -> Self {
        Self {
            mismatch: None,
            signed_diff: None,
            abs_diff: None,
            rel_diff: None,
            ulp: None,
            exact_int_abs: None,
            is_fill_mismatch: false,
            is_nan_mismatch: false,
            is_inf_mismatch: false,
            is_mask_mismatch: false,
        }
    }

    fn finite_pair(
        signed: f64,
        abs: f64,
        rel: Option<f64>,
        ulp: Option<u64>,
        mismatch: Option<MismatchReason>,
    ) -> Self {
        Self {
            mismatch,
            signed_diff: Some(signed),
            abs_diff: Some(abs),
            rel_diff: rel,
            ulp,
            exact_int_abs: None,
            is_fill_mismatch: false,
            is_nan_mismatch: false,
            is_inf_mismatch: false,
            is_mask_mismatch: false,
        }
    }

    fn mask_mismatch(reason: MismatchReason, fill: bool, nan: bool, inf: bool) -> Self {
        Self {
            mismatch: Some(reason),
            signed_diff: None,
            abs_diff: None,
            rel_diff: None,
            ulp: None,
            exact_int_abs: None,
            is_fill_mismatch: fill,
            is_nan_mismatch: nan,
            is_inf_mismatch: inf,
            is_mask_mismatch: true,
        }
    }
}

/// Compensated running sum (Neumaier variant of Kahan summation).
#[derive(Debug, Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    comp: f64,
}

impl CompensatedSum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    fn merge(&mut self, other: &Self) {
        self.add(other.sum);
        self.add(other.comp);
    }

    fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Per-slab / per-variable deterministic statistics accumulator.
#[derive(Debug, Clone, Default)]
pub(crate) struct StatsAccumulator {
    pub(crate) n_compared: u64,
    pub(crate) n_differing: u64,
    pub(crate) n_mask_mismatch: u64,
    pub(crate) n_fill_mismatch: u64,
    pub(crate) n_nan_mismatch: u64,
    pub(crate) n_inf_mismatch: u64,
    n_finite: u64,
    sum_abs: CompensatedSum,
    // Overflow-safe sum of squares via dynamic scaling (`sum_sq * scale^2`).
    sq_scale: f64,
    sum_sq: CompensatedSum,
    pub(crate) min_diff: Option<f64>,
    pub(crate) max_diff: Option<f64>,
    pub(crate) max_abs_diff: Option<f64>,
    pub(crate) max_rel_diff: Option<f64>,
    pub(crate) max_ulp: Option<u64>,
    pub(crate) exact_int_max_abs: Option<u128>,
    pub(crate) worst_index: Option<Vec<u64>>,
    worst_rank_key: (bool, f64, u128),
    pub(crate) samples: Vec<DiffSample>,
    pub(crate) truncated: bool,
}

impl StatsAccumulator {
    pub(crate) fn truncated() -> Self {
        Self {
            truncated: true,
            ..Self::default()
        }
    }

    fn add_sq(&mut self, abs_val: f64) {
        if abs_val == 0.0 {
            return;
        }
        if self.sq_scale == 0.0 {
            self.sq_scale = abs_val;
            self.sum_sq.add(1.0);
        } else if abs_val > self.sq_scale {
            let ratio = self.sq_scale / abs_val;
            let r2 = ratio * ratio;
            self.sum_sq.sum *= r2;
            self.sum_sq.comp *= r2;
            self.sq_scale = abs_val;
            self.sum_sq.add(1.0);
        } else {
            let ratio = abs_val / self.sq_scale;
            self.sum_sq.add(ratio * ratio);
        }
    }

    fn merge_sq(&mut self, other_scale: f64, other_sum_sq: CompensatedSum) {
        if other_scale == 0.0 {
            return;
        }
        if self.sq_scale == 0.0 {
            self.sq_scale = other_scale;
            self.sum_sq = other_sum_sq;
        } else if other_scale > self.sq_scale {
            let ratio = self.sq_scale / other_scale;
            let r2 = ratio * ratio;
            self.sum_sq.sum *= r2;
            self.sum_sq.comp *= r2;
            self.sq_scale = other_scale;
            self.sum_sq.merge(&other_sum_sq);
        } else {
            let ratio = other_scale / self.sq_scale;
            let r2 = ratio * ratio;
            let scaled = CompensatedSum {
                sum: other_sum_sq.sum * r2,
                comp: other_sum_sq.comp * r2,
            };
            self.sum_sq.merge(&scaled);
        }
    }

    fn consider_worst(
        &mut self,
        is_mask: bool,
        abs_diff: f64,
        int_abs: u128,
        index_fn: &impl Fn() -> Vec<u64>,
    ) {
        let key = (is_mask, abs_diff, int_abs);
        let better = match (self.worst_index.is_some(), key.0, self.worst_rank_key.0) {
            (false, _, _) => true,
            (true, true, false) => true,
            (true, false, true) => false,
            (true, _, _) => {
                key.2 > self.worst_rank_key.2
                    || (key.2 == self.worst_rank_key.2 && key.1 > self.worst_rank_key.1)
            }
        };
        if better {
            self.worst_rank_key = key;
            self.worst_index = Some(index_fn());
        }
    }

    pub(crate) fn record_outcome(
        &mut self,
        outcome: &ElementOutcome,
        index: impl Fn() -> Vec<u64>,
        left_str: impl Fn() -> String,
        right_str: impl Fn() -> String,
        sample_limit: usize,
    ) {
        self.n_compared = self.n_compared.saturating_add(1);
        if let Some(signed) = outcome.signed_diff {
            self.min_diff = Some(self.min_diff.map_or(signed, |m| m.min(signed)));
            self.max_diff = Some(self.max_diff.map_or(signed, |m| m.max(signed)));
        }
        if let Some(abs) = outcome.abs_diff {
            if abs.is_finite() {
                self.n_finite = self.n_finite.saturating_add(1);
                self.sum_abs.add(abs);
                self.add_sq(abs);
            }
            self.max_abs_diff = Some(self.max_abs_diff.map_or(abs, |m| m.max(abs)));
        }
        if let Some(rel) = outcome.rel_diff {
            self.max_rel_diff = Some(self.max_rel_diff.map_or(rel, |m| m.max(rel)));
        }
        if let Some(u) = outcome.ulp {
            self.max_ulp = Some(self.max_ulp.map_or(u, |m| m.max(u)));
        }
        if let Some(int_abs) = outcome.exact_int_abs {
            self.exact_int_max_abs =
                Some(self.exact_int_max_abs.map_or(int_abs, |m| m.max(int_abs)));
        }
        if let Some(reason) = outcome.mismatch {
            self.n_differing = self.n_differing.saturating_add(1);
            if outcome.is_mask_mismatch {
                self.n_mask_mismatch = self.n_mask_mismatch.saturating_add(1);
            }
            if outcome.is_fill_mismatch {
                self.n_fill_mismatch = self.n_fill_mismatch.saturating_add(1);
            }
            if outcome.is_nan_mismatch {
                self.n_nan_mismatch = self.n_nan_mismatch.saturating_add(1);
            }
            if outcome.is_inf_mismatch {
                self.n_inf_mismatch = self.n_inf_mismatch.saturating_add(1);
            }
            let abs_key = outcome.abs_diff.unwrap_or(0.0);
            let int_key = outcome.exact_int_abs.unwrap_or(0);
            self.consider_worst(outcome.is_mask_mismatch, abs_key, int_key, &index);
            if self.samples.len() < sample_limit {
                self.samples.push(DiffSample {
                    index: index(),
                    left: left_str(),
                    right: right_str(),
                    abs_diff: outcome.abs_diff,
                    rel_diff: outcome.rel_diff,
                    ulp: outcome.ulp,
                    reason,
                });
            }
        }
    }

    pub(crate) fn merge(&mut self, other: StatsAccumulator, sample_limit: usize) {
        self.n_compared = self.n_compared.saturating_add(other.n_compared);
        self.n_differing = self.n_differing.saturating_add(other.n_differing);
        self.n_mask_mismatch = self.n_mask_mismatch.saturating_add(other.n_mask_mismatch);
        self.n_fill_mismatch = self.n_fill_mismatch.saturating_add(other.n_fill_mismatch);
        self.n_nan_mismatch = self.n_nan_mismatch.saturating_add(other.n_nan_mismatch);
        self.n_inf_mismatch = self.n_inf_mismatch.saturating_add(other.n_inf_mismatch);
        self.n_finite = self.n_finite.saturating_add(other.n_finite);
        self.sum_abs.merge(&other.sum_abs);
        self.merge_sq(other.sq_scale, other.sum_sq);
        if let Some(v) = other.min_diff {
            self.min_diff = Some(self.min_diff.map_or(v, |m| m.min(v)));
        }
        if let Some(v) = other.max_diff {
            self.max_diff = Some(self.max_diff.map_or(v, |m| m.max(v)));
        }
        if let Some(v) = other.max_abs_diff {
            self.max_abs_diff = Some(self.max_abs_diff.map_or(v, |m| m.max(v)));
        }
        if let Some(v) = other.max_rel_diff {
            self.max_rel_diff = Some(self.max_rel_diff.map_or(v, |m| m.max(v)));
        }
        if let Some(v) = other.max_ulp {
            self.max_ulp = Some(self.max_ulp.map_or(v, |m| m.max(v)));
        }
        if let Some(v) = other.exact_int_max_abs {
            self.exact_int_max_abs = Some(self.exact_int_max_abs.map_or(v, |m| m.max(v)));
        }
        if let Some(idx) = other.worst_index {
            let key = other.worst_rank_key;
            let better = match (self.worst_index.is_some(), key.0, self.worst_rank_key.0) {
                (false, _, _) => true,
                (true, true, false) => true,
                (true, false, true) => false,
                (true, _, _) => {
                    key.2 > self.worst_rank_key.2
                        || (key.2 == self.worst_rank_key.2 && key.1 > self.worst_rank_key.1)
                }
            };
            if better {
                self.worst_rank_key = key;
                self.worst_index = Some(idx);
            }
        }
        let room = sample_limit.saturating_sub(self.samples.len());
        if room > 0 {
            self.samples.extend(other.samples.into_iter().take(room));
        }
        self.truncated |= other.truncated;
    }

    pub(crate) fn finalize(
        self,
        name: String,
        left_dtype: String,
        right_dtype: String,
        shape: Vec<u64>,
        n_elements: u64,
    ) -> VariableDiffStats {
        let (mean_abs_diff, rmse) = if self.n_finite == 0 {
            (None, None)
        } else {
            let denom = self.n_finite as f64;
            let mean_abs = self.sum_abs.total() / denom;
            let rms = if self.sq_scale == 0.0 {
                0.0
            } else {
                self.sq_scale * (self.sum_sq.total() / denom).sqrt()
            };
            (Some(mean_abs), Some(rms))
        };
        VariableDiffStats {
            name,
            left_dtype,
            right_dtype,
            shape,
            n_elements,
            n_compared: self.n_compared,
            n_differing: self.n_differing,
            n_mask_mismatch: self.n_mask_mismatch,
            n_fill_mismatch: self.n_fill_mismatch,
            n_nan_mismatch: self.n_nan_mismatch,
            n_inf_mismatch: self.n_inf_mismatch,
            min_diff: self.min_diff,
            max_diff: self.max_diff,
            max_abs_diff: self.max_abs_diff,
            max_rel_diff: self.max_rel_diff,
            max_ulp: self.max_ulp,
            mean_abs_diff,
            rmse,
            exact_int_max_abs: self.exact_int_max_abs,
            worst_index: self.worst_index,
            samples: self.samples,
            truncated: self.truncated,
        }
    }
}

/// Optional resolved fill/missing predicate extracted from a variable via `masked.rs`.
#[derive(Debug, Clone)]
pub(crate) struct VarFillMask {
    params: Option<ResolvedMaskParams>,
    nan_is_fill: bool,
}

impl VarFillMask {
    pub(crate) fn from_variable(var: &NcVariable, enabled: bool) -> Self {
        if !enabled {
            return Self {
                params: None,
                nan_is_fill: false,
            };
        }
        let nan_is_fill = var
            .attribute("_FillValue")
            .is_some_and(|attr| match &attr.value {
                NcAttrValue::Floats(v) => v.len() == 1 && v[0].is_nan(),
                NcAttrValue::Doubles(v) => v.len() == 1 && v[0].is_nan(),
                _ => false,
            });
        let params = ResolvedMaskParams::try_from_variable_with_options(var, true)
            .ok()
            .flatten();
        Self {
            params,
            nan_is_fill,
        }
    }

    pub(crate) fn is_fill_f64(&self, v: f64) -> bool {
        (self.nan_is_fill && v.is_nan()) || self.params.as_ref().is_some_and(|p| p.masks_f64(v))
    }

    pub(crate) fn is_fill_i128(&self, v: i128) -> bool {
        self.params.as_ref().is_some_and(|p| p.masks_i128(v))
    }
}

/// Monotonic IEEE-754 ordering key where `-0.0` and `+0.0` collapse to the same midpoint.
fn ordered_key_u64(bits: u64, sign_mask: u64) -> u64 {
    let mag = bits & !sign_mask;
    if mag == 0 {
        sign_mask
    } else if (bits & sign_mask) != 0 {
        sign_mask - mag
    } else {
        sign_mask | mag
    }
}

/// IEEE-754 ULP distance between two finite `f32` values (`-0.0` and `+0.0` are 0 ULPs apart).
pub(crate) fn ulp_distance_f32(a: f32, b: f32) -> u64 {
    let ka = ordered_key_u64(u64::from(a.to_bits()), 1u64 << 31);
    let kb = ordered_key_u64(u64::from(b.to_bits()), 1u64 << 31);
    ka.abs_diff(kb)
}

/// IEEE-754 ULP distance between two finite `f64` values (`-0.0` and `+0.0` are 0 ULPs apart).
pub(crate) fn ulp_distance_f64(a: f64, b: f64) -> u64 {
    let ka = ordered_key_u64(a.to_bits(), 1u64 << 63);
    let kb = ordered_key_u64(b.to_bits(), 1u64 << 63);
    ka.abs_diff(kb)
}

fn rel_diff_f64(abs_diff: f64, rhs: f64) -> Option<f64> {
    if abs_diff == 0.0 {
        Some(0.0)
    } else {
        let denom = rhs.abs();
        if denom == 0.0 {
            Some(f64::INFINITY)
        } else {
            Some(abs_diff / denom)
        }
    }
}

fn passes_float_tolerance(abs_diff: f64, rhs: f64, ulp: u64, opts: &DiffOptions) -> bool {
    let has_abs_rel = opts.atol > 0.0 || opts.rtol > 0.0;
    match (has_abs_rel, opts.max_ulp) {
        (false, None) => abs_diff == 0.0,
        (true, None) => abs_diff <= opts.atol + opts.rtol * rhs.abs(),
        (false, Some(max_u)) => ulp <= max_u,
        (true, Some(max_u)) => abs_diff <= opts.atol + opts.rtol * rhs.abs() && ulp <= max_u,
    }
}

/// Inputs for comparing a single floating-point pair with precomputed bit patterns and ULP.
struct FloatPair {
    a: f64,
    b: f64,
    a_bits: u64,
    b_bits: u64,
    ulp: u64,
    a_fill: bool,
    b_fill: bool,
}

fn compare_float_pair_with_bits(pair: FloatPair, opts: &DiffOptions) -> ElementOutcome {
    let FloatPair {
        a,
        b,
        a_bits,
        b_bits,
        ulp,
        a_fill,
        b_fill,
    } = pair;
    if opts.check_fill_mask && a_fill != b_fill {
        return ElementOutcome::mask_mismatch(MismatchReason::FillMask, true, false, false);
    }
    if opts.check_fill_mask && a_fill && b_fill {
        return ElementOutcome::equal();
    }
    let a_nan = a.is_nan();
    let b_nan = b.is_nan();
    if a_nan || b_nan {
        if a_nan != b_nan {
            return ElementOutcome::mask_mismatch(MismatchReason::NaNVsFinite, false, true, false);
        }
        if !opts.equal_nan {
            return ElementOutcome::mask_mismatch(MismatchReason::NaNVsNaN, false, true, false);
        }
        if opts.check_nan_payload
            && opts.atol == 0.0
            && opts.rtol == 0.0
            && opts.max_ulp.is_none()
            && a_bits != b_bits
        {
            return ElementOutcome::mask_mismatch(MismatchReason::NaNPayload, false, true, false);
        }
        return ElementOutcome::equal();
    }
    if a.is_infinite() || b.is_infinite() {
        if a.is_infinite() != b.is_infinite() {
            return ElementOutcome::mask_mismatch(MismatchReason::InfVsFinite, false, false, true);
        }
        if a.is_sign_positive() != b.is_sign_positive() {
            return ElementOutcome::mask_mismatch(MismatchReason::InfSign, false, false, true);
        }
        return ElementOutcome::equal();
    }
    let signed_zero_mismatch = opts.check_signed_zero
        && a == 0.0
        && b == 0.0
        && a.is_sign_negative() != b.is_sign_negative();
    let signed = a - b;
    let abs = signed.abs();
    let rel = rel_diff_f64(abs, b);
    let mismatch = if signed_zero_mismatch {
        Some(MismatchReason::SignedZero)
    } else if passes_float_tolerance(abs, b, ulp, opts) {
        None
    } else {
        Some(MismatchReason::Value)
    };
    ElementOutcome::finite_pair(signed, abs, rel, Some(ulp), mismatch)
}

pub(crate) fn compare_f32_pair(
    a: f32,
    b: f32,
    left_mask: &VarFillMask,
    right_mask: &VarFillMask,
    opts: &DiffOptions,
) -> ElementOutcome {
    let af = f64::from(a);
    let bf = f64::from(b);
    compare_float_pair_with_bits(
        FloatPair {
            a: af,
            b: bf,
            a_bits: u64::from(a.to_bits()),
            b_bits: u64::from(b.to_bits()),
            ulp: ulp_distance_f32(a, b),
            a_fill: left_mask.is_fill_f64(af),
            b_fill: right_mask.is_fill_f64(bf),
        },
        opts,
    )
}

pub(crate) fn compare_f64_pair(
    a: f64,
    b: f64,
    left_mask: &VarFillMask,
    right_mask: &VarFillMask,
    opts: &DiffOptions,
) -> ElementOutcome {
    compare_f64_with_fills(
        a,
        b,
        left_mask.is_fill_f64(a),
        right_mask.is_fill_f64(b),
        opts,
    )
}

pub(crate) fn compare_mixed_i128_f64_pair(
    a: i128,
    b: f64,
    left_mask: &VarFillMask,
    right_mask: &VarFillMask,
    opts: &DiffOptions,
) -> ElementOutcome {
    compare_f64_with_fills(
        a as f64,
        b,
        left_mask.is_fill_i128(a),
        right_mask.is_fill_f64(b),
        opts,
    )
}

pub(crate) fn compare_mixed_f64_i128_pair(
    a: f64,
    b: i128,
    left_mask: &VarFillMask,
    right_mask: &VarFillMask,
    opts: &DiffOptions,
) -> ElementOutcome {
    compare_f64_with_fills(
        a,
        b as f64,
        left_mask.is_fill_f64(a),
        right_mask.is_fill_i128(b),
        opts,
    )
}

fn compare_f64_with_fills(
    a: f64,
    b: f64,
    a_fill: bool,
    b_fill: bool,
    opts: &DiffOptions,
) -> ElementOutcome {
    compare_float_pair_with_bits(
        FloatPair {
            a,
            b,
            a_bits: a.to_bits(),
            b_bits: b.to_bits(),
            ulp: ulp_distance_f64(a, b),
            a_fill,
            b_fill,
        },
        opts,
    )
}

pub(crate) fn compare_i128_pair(
    a: i128,
    b: i128,
    left_mask: &VarFillMask,
    right_mask: &VarFillMask,
    opts: &DiffOptions,
) -> ElementOutcome {
    if opts.check_fill_mask {
        let af = left_mask.is_fill_i128(a);
        let bf = right_mask.is_fill_i128(b);
        if af != bf {
            return ElementOutcome::mask_mismatch(MismatchReason::FillMask, true, false, false);
        }
        if af && bf {
            return ElementOutcome::equal();
        }
    }
    let signed_i128 = a.saturating_sub(b);
    let abs_u128 = a.abs_diff(b);
    let abs_f64 = abs_u128 as f64;
    let signed_f64 = signed_i128 as f64;
    let b_f64 = b as f64;
    let rel = rel_diff_f64(abs_f64, b_f64);
    let ok = if opts.atol == 0.0 && opts.rtol == 0.0 {
        abs_u128 == 0
    } else {
        abs_f64 <= opts.atol + opts.rtol * b_f64.abs()
    };
    ElementOutcome {
        mismatch: if ok {
            None
        } else {
            Some(MismatchReason::Value)
        },
        signed_diff: Some(signed_f64),
        abs_diff: Some(abs_f64),
        rel_diff: rel,
        ulp: None,
        exact_int_abs: Some(abs_u128),
        is_fill_mismatch: false,
        is_nan_mismatch: false,
        is_inf_mismatch: false,
        is_mask_mismatch: false,
    }
}

pub(crate) fn is_integer_type(dtype: &NcType) -> bool {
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

pub(crate) fn is_numeric_type(dtype: &NcType) -> bool {
    is_integer_type(dtype) || matches!(dtype, NcType::Float | NcType::Double)
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc_values_equal(left: &NcValue, right: &NcValue, opts: &DiffOptions) -> bool {
    let no_mask = VarFillMask {
        params: None,
        nan_is_fill: false,
    };
    match (left, right) {
        (NcValue::Byte(a), NcValue::Byte(b)) => a == b,
        (NcValue::UByte(a), NcValue::UByte(b)) => a == b,
        (NcValue::Char(a), NcValue::Char(b)) => a == b,
        (NcValue::Short(a), NcValue::Short(b)) => a == b,
        (NcValue::UShort(a), NcValue::UShort(b)) => a == b,
        (NcValue::Int(a), NcValue::Int(b)) => a == b,
        (NcValue::UInt(a), NcValue::UInt(b)) => a == b,
        (NcValue::Int64(a), NcValue::Int64(b)) => a == b,
        (NcValue::UInt64(a), NcValue::UInt64(b)) => a == b,
        (NcValue::Float(a), NcValue::Float(b)) => {
            compare_f32_pair(*a, *b, &no_mask, &no_mask, opts)
                .mismatch
                .is_none()
        }
        (NcValue::Double(a), NcValue::Double(b)) => {
            compare_f64_pair(*a, *b, &no_mask, &no_mask, opts)
                .mismatch
                .is_none()
        }
        (NcValue::String(a), NcValue::String(b)) => a == b,
        (NcValue::Enum(a), NcValue::Enum(b)) => {
            a.value.as_i128() == b.value.as_i128() && a.member == b.member
        }
        (NcValue::Opaque(a), NcValue::Opaque(b)) => a == b,
        (NcValue::Compound(a), NcValue::Compound(b)) => {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(fa, fb)| {
                    fa.name == fb.name && nc_values_equal(&fa.value, &fb.value, opts)
                })
        }
        (NcValue::Array(a), NcValue::Array(b)) => {
            a.dims == b.dims
                && a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(b.values.iter())
                    .all(|(va, vb)| nc_values_equal(va, vb, opts))
        }
        (NcValue::VLen(a), NcValue::VLen(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(va, vb)| nc_values_equal(va, vb, opts))
        }
        _ => false,
    }
}
