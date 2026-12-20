//! Memory-bounded streaming slab planner and optional Rayon chunk-parallel comparator.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ndarray::ArrayD;

use crate::diff::numeric::{
    compare_f32_pair, compare_f64_pair, compare_i128_pair, is_integer_type, ElementOutcome,
    StatsAccumulator, VarFillMask,
};
use crate::diff::schema::MatchedVariable;
use crate::diff::{DiffOptions, MismatchReason, VariableDiffStats};
use crate::error::{Error, Result};
use crate::types::{NcSliceInfo, NcSliceInfoElem, NcType};
use crate::{NcFile, NcReadable};

/// Non-overlapping N-D hyperslab aligned across left and right variables.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SlabBox {
    starts: Vec<u64>,
    lens: Vec<u64>,
}

impl SlabBox {
    fn to_slice_info(&self) -> Result<NcSliceInfo> {
        let mut elems = Vec::with_capacity(self.starts.len());
        for (&start, &len) in self.starts.iter().zip(self.lens.iter()) {
            let end = start
                .checked_add(len)
                .ok_or_else(|| Error::InvalidData("diff slab end overflows u64".to_string()))?;
            elems.push(NcSliceInfoElem::Slice {
                start,
                end,
                step: 1,
            });
        }
        Ok(NcSliceInfo { selections: elems })
    }

    fn global_index(&self, flat: usize) -> Vec<u64> {
        let rank = self.lens.len();
        if rank == 0 {
            return Vec::new();
        }
        let mut idx = vec![0u64; rank];
        let mut rem = u64::try_from(flat).unwrap_or(u64::MAX);
        for d in (0..rank).rev() {
            let dim_len = self.lens[d].max(1);
            idx[d] = self.starts[d].saturating_add(rem % dim_len);
            rem /= dim_len;
        }
        idx
    }
}

fn checked_elem_count(shape: &[u64]) -> Result<u64> {
    shape.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::InvalidData("variable element count overflows u64".to_string()))
    })
}

fn tile_bytes(tile: &[u64], elem_bytes: usize) -> u128 {
    let elems = tile
        .iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(u128::from(d)));
    elems
        .saturating_mul(u128::try_from(elem_bytes.max(1)).unwrap_or(u128::MAX))
        .saturating_mul(2)
}

/// Partition `shape` into non-overlapping slabs whose combined left+right buffers fit
/// within `budget_bytes`, aligning to `max(left_chunk, right_chunk)` when possible.
fn plan_slabs(
    shape: &[u64],
    left_chunks: Option<&[u64]>,
    right_chunks: Option<&[u64]>,
    elem_bytes: usize,
    budget_bytes: usize,
) -> Result<Vec<SlabBox>> {
    if shape.is_empty() {
        return Ok(vec![SlabBox {
            starts: Vec::new(),
            lens: Vec::new(),
        }]);
    }
    if shape.contains(&0) {
        return Ok(Vec::new());
    }

    let rank = shape.len();
    let mut tile: Vec<u64> = (0..rank)
        .map(|d| {
            let lc = left_chunks.and_then(|c| c.get(d)).copied().unwrap_or(0);
            let rc = right_chunks.and_then(|c| c.get(d)).copied().unwrap_or(0);
            let target = lc.max(rc);
            if target == 0 {
                shape[d]
            } else {
                target.min(shape[d])
            }
        })
        .collect();

    let budget = u128::try_from(budget_bytes.max(2 * elem_bytes.max(1))).unwrap_or(u128::MAX);

    // Shrink outer dimensions first so slab reads stay contiguous along inner axes.
    while tile_bytes(&tile, elem_bytes) > budget {
        let mut shrank = false;
        for d in 0..rank {
            if tile[d] > 1 {
                let current_bytes = tile_bytes(&tile, elem_bytes);
                let ratio = current_bytes.div_ceil(budget).max(2);
                let target = u128::from(tile[d]).div_ceil(ratio);
                let next = u64::try_from(target).unwrap_or(1).max(1);
                tile[d] = if next >= tile[d] { tile[d] / 2 } else { next }.max(1);
                shrank = true;
                break;
            }
        }
        if !shrank {
            break;
        }
    }

    // Grow tile along contiguous inner dims when default/chunk tile is smaller than budget.
    for d in (0..rank).rev() {
        if tile[d] < shape[d] {
            let per_other = tile_bytes(&tile, elem_bytes) / u128::from(tile[d].max(1));
            if let Some(max_ext) = budget.checked_div(per_other) {
                let max_u64 = u64::try_from(max_ext).unwrap_or(shape[d]).max(tile[d]);
                let step = tile[d];
                let mult = (max_u64 / step).max(1);
                tile[d] = step.saturating_mul(mult).min(shape[d]);
            }
        }
    }

    let mut slabs = Vec::new();
    let mut starts = vec![0u64; rank];
    loop {
        let lens: Vec<u64> = (0..rank)
            .map(|d| tile[d].min(shape[d].saturating_sub(starts[d])))
            .collect();
        slabs.push(SlabBox {
            starts: starts.clone(),
            lens,
        });
        let mut carry = rank;
        while carry > 0 {
            carry -= 1;
            let next = starts[carry].saturating_add(tile[carry]);
            if next < shape[carry] {
                starts[carry] = next;
                break;
            }
            starts[carry] = 0;
            if carry == 0 {
                return Ok(slabs);
            }
        }
    }
}

enum DiffClaim {
    Accepted,
    AcceptedLimitReached,
    RejectedLimitReached,
}

struct StopState {
    stop: AtomicBool,
    diffs: AtomicU64,
    limit: Option<u64>,
}

impl StopState {
    fn new(limit: Option<usize>) -> Self {
        Self {
            stop: AtomicBool::new(false),
            diffs: AtomicU64::new(0),
            limit: limit.map(|l| u64::try_from(l).unwrap_or(u64::MAX)),
        }
    }

    fn should_stop(&self) -> bool {
        self.limit.is_some() && self.stop.load(Ordering::Acquire)
    }

    fn try_claim_mismatch(&self) -> DiffClaim {
        let Some(limit) = self.limit else {
            return DiffClaim::Accepted;
        };
        loop {
            let cur = self.diffs.load(Ordering::Acquire);
            if cur >= limit {
                self.stop.store(true, Ordering::Release);
                return DiffClaim::RejectedLimitReached;
            }
            if self
                .diffs
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if cur + 1 >= limit {
                    self.stop.store(true, Ordering::Release);
                    return DiffClaim::AcceptedLimitReached;
                }
                return DiffClaim::Accepted;
            }
        }
    }
}

fn effective_diff_limit(opts: &DiffOptions, remaining_global: Option<usize>) -> Option<usize> {
    match (opts.effective_max_diffs_per_var(), remaining_global) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

struct SlabRecordTarget<'a> {
    slab: &'a SlabBox,
    flat: usize,
    record_samples: usize,
}

fn record_outcome_with_limit(
    acc: &mut StatsAccumulator,
    stop: &StopState,
    outcome: &ElementOutcome,
    target: SlabRecordTarget<'_>,
    left_str: impl Fn() -> String,
    right_str: impl Fn() -> String,
) -> bool {
    let idx = || target.slab.global_index(target.flat);
    if outcome.mismatch.is_some() {
        match stop.try_claim_mismatch() {
            DiffClaim::Accepted => {
                acc.record_outcome(outcome, idx, left_str, right_str, target.record_samples);
                false
            }
            DiffClaim::AcceptedLimitReached => {
                acc.record_outcome(outcome, idx, left_str, right_str, target.record_samples);
                acc.truncated = true;
                true
            }
            DiffClaim::RejectedLimitReached => {
                acc.truncated = true;
                true
            }
        }
    } else {
        acc.record_outcome(outcome, idx, left_str, right_str, target.record_samples);
        false
    }
}

fn compare_slab_slice<T, F, S>(
    left: &[T],
    right: &[T],
    slab: &SlabBox,
    stop: &StopState,
    opts: &DiffOptions,
    cmp_item: F,
    fmt_item: S,
) -> StatsAccumulator
where
    F: FnMut(&T, &T) -> ElementOutcome,
    S: Fn(&T) -> String,
{
    compare_slab_slice_pair(
        left, right, slab, stop, opts, cmp_item, &fmt_item, &fmt_item,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared slab comparison loop avoids duplicating limit tracking for mixed numeric types"
)]
fn compare_slab_slice_pair<L, R, F, SL, SR>(
    left: &[L],
    right: &[R],
    slab: &SlabBox,
    stop: &StopState,
    opts: &DiffOptions,
    mut cmp_item: F,
    fmt_left: SL,
    fmt_right: SR,
) -> StatsAccumulator
where
    F: FnMut(&L, &R) -> ElementOutcome,
    SL: Fn(&L) -> String,
    SR: Fn(&R) -> String,
{
    let mut acc = StatsAccumulator::default();
    if left.len() != right.len() {
        let outcome = mismatch_outcome(MismatchReason::LengthMismatch);
        let _ = record_outcome_with_limit(
            &mut acc,
            stop,
            &outcome,
            SlabRecordTarget {
                slab,
                flat: 0,
                record_samples: opts.record_samples,
            },
            || format!("len={}", left.len()),
            || format!("len={}", right.len()),
        );
        acc.truncated = true;
        return acc;
    }
    for (flat, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        if stop.should_stop() {
            acc.truncated = true;
            break;
        }
        let outcome = cmp_item(a, b);
        if record_outcome_with_limit(
            &mut acc,
            stop,
            &outcome,
            SlabRecordTarget {
                slab,
                flat,
                record_samples: opts.record_samples,
            },
            || fmt_left(a),
            || fmt_right(b),
        ) {
            break;
        }
    }
    acc
}

fn array_to_vec<T: Clone>(arr: ArrayD<T>) -> Vec<T> {
    arr.into_iter().collect()
}

fn read_typed_slab<T: NcReadable>(
    file: &NcFile,
    name: &str,
    slab: &SlabBox,
    is_scalar: bool,
) -> Result<Vec<T>> {
    let arr = if is_scalar {
        file.read_variable::<T>(name)?
    } else {
        file.read_variable_slice::<T>(name, &slab.to_slice_info()?)?
    };
    Ok(array_to_vec(arr))
}

fn read_f64_slab(file: &NcFile, name: &str, slab: &SlabBox, is_scalar: bool) -> Result<Vec<f64>> {
    let arr = if is_scalar {
        file.read_variable_as_f64(name)?
    } else {
        file.read_variable_slice_as_f64(name, &slab.to_slice_info()?)?
    };
    Ok(array_to_vec(arr))
}

fn read_int_slab_as_i128(
    file: &NcFile,
    name: &str,
    dtype: &NcType,
    sign: Option<crate::unpack::SignParams>,
    slab: &SlabBox,
    is_scalar: bool,
) -> Result<Vec<i128>> {
    macro_rules! read_widened {
        ($ty:ty) => {
            Ok(read_typed_slab::<$ty>(file, name, slab, is_scalar)?
                .into_iter()
                .map(|raw| {
                    let v = i128::from(raw);
                    sign.map_or(v, |s| s.reinterpret_i128(v))
                })
                .collect())
        };
    }
    match dtype {
        NcType::Byte => read_widened!(i8),
        NcType::UByte => read_widened!(u8),
        NcType::Short => read_widened!(i16),
        NcType::UShort => read_widened!(u16),
        NcType::Int => read_widened!(i32),
        NcType::UInt => read_widened!(u32),
        NcType::Int64 => read_widened!(i64),
        NcType::UInt64 => read_widened!(u64),
        other => Err(Error::TypeMismatch {
            expected: "integer variable".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

fn mismatch_outcome(reason: MismatchReason) -> ElementOutcome {
    ElementOutcome {
        mismatch: Some(reason),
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

fn eq_outcome(equal: bool) -> ElementOutcome {
    if equal {
        ElementOutcome {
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
    } else {
        mismatch_outcome(MismatchReason::Value)
    }
}

struct SlabCompareCtx<'a> {
    left: &'a NcFile,
    right: &'a NcFile,
    matched: &'a MatchedVariable,
    lmask: &'a VarFillMask,
    rmask: &'a VarFillMask,
    stop: &'a StopState,
    opts: &'a DiffOptions,
}

fn compare_one_slab(ctx: &SlabCompareCtx<'_>, slab: &SlabBox) -> Result<StatsAccumulator> {
    let SlabCompareCtx {
        left,
        right,
        matched,
        lmask,
        rmask,
        stop,
        opts,
    } = *ctx;
    if stop.should_stop() {
        return Ok(StatsAccumulator::truncated());
    }

    let is_scalar = slab.starts.is_empty();
    let path = matched.path.as_str();
    let ld = &matched.left.dtype;
    let rd = &matched.right.dtype;

    if *ld == NcType::Float && *rd == NcType::Float {
        let lv = read_typed_slab::<f32>(left, path, slab, is_scalar)?;
        let rv = read_typed_slab::<f32>(right, path, slab, is_scalar)?;
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| compare_f32_pair(*a, *b, lmask, rmask, opts),
            ToString::to_string,
        ));
    }
    if *ld == NcType::Double && *rd == NcType::Double {
        let lv = read_typed_slab::<f64>(left, path, slab, is_scalar)?;
        let rv = read_typed_slab::<f64>(right, path, slab, is_scalar)?;
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| compare_f64_pair(*a, *b, lmask, rmask, opts),
            ToString::to_string,
        ));
    }
    if is_integer_type(ld) && is_integer_type(rd) {
        let lsign = crate::unpack::SignParams::from_variable(&matched.left);
        let rsign = crate::unpack::SignParams::from_variable(&matched.right);
        let lv = read_int_slab_as_i128(left, path, ld, lsign, slab, is_scalar)?;
        let rv = read_int_slab_as_i128(right, path, rd, rsign, slab, is_scalar)?;
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| compare_i128_pair(*a, *b, lmask, rmask, opts),
            ToString::to_string,
        ));
    }
    if *ld == NcType::Char && *rd == NcType::Char {
        let lv = if is_scalar {
            array_to_vec(left.read_char_bytes(path)?)
        } else {
            array_to_vec(left.read_char_slice(path, &slab.to_slice_info()?)?)
        };
        let rv = if is_scalar {
            array_to_vec(right.read_char_bytes(path)?)
        } else {
            array_to_vec(right.read_char_slice(path, &slab.to_slice_info()?)?)
        };
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| eq_outcome(a == b),
            ToString::to_string,
        ));
    }
    if *ld == NcType::String && *rd == NcType::String {
        let lv = if is_scalar {
            left.read_variable_as_strings(path)?
        } else {
            left.read_variable_strings_slice(path, &slab.to_slice_info()?)?
        };
        let rv = if is_scalar {
            right.read_variable_as_strings(path)?
        } else {
            right.read_variable_strings_slice(path, &slab.to_slice_info()?)?
        };
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| eq_outcome(a == b),
            Clone::clone,
        ));
    }

    #[cfg(feature = "netcdf4")]
    if !crate::diff::numeric::is_numeric_type(ld) && *ld == *rd {
        let lv = if is_scalar {
            array_to_vec(left.read_variable_user_defined(path)?)
        } else {
            array_to_vec(left.read_variable_user_defined_slice(path, &slab.to_slice_info()?)?)
        };
        let rv = if is_scalar {
            array_to_vec(right.read_variable_user_defined(path)?)
        } else {
            array_to_vec(right.read_variable_user_defined_slice(path, &slab.to_slice_info()?)?)
        };
        return Ok(compare_slab_slice(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| eq_outcome(crate::diff::numeric::nc_values_equal(a, b, opts)),
            |v| format!("{v:?}"),
        ));
    }

    // Mixed numeric dtypes (when `force_dtype_compare` is enabled):
    // keep integer slabs in exact `i128` (with `_Unsigned`) so 64-bit integer
    // default or non-f64-exact fills are never rounded before masking.
    if is_integer_type(ld) {
        let lsign = crate::unpack::SignParams::from_variable(&matched.left);
        let lv = read_int_slab_as_i128(left, path, ld, lsign, slab, is_scalar)?;
        let rv = read_f64_slab(right, path, slab, is_scalar)?;
        return Ok(compare_slab_slice_pair(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| crate::diff::numeric::compare_mixed_i128_f64_pair(*a, *b, lmask, rmask, opts),
            ToString::to_string,
            ToString::to_string,
        ));
    }
    if is_integer_type(rd) {
        let rsign = crate::unpack::SignParams::from_variable(&matched.right);
        let lv = read_f64_slab(left, path, slab, is_scalar)?;
        let rv = read_int_slab_as_i128(right, path, rd, rsign, slab, is_scalar)?;
        return Ok(compare_slab_slice_pair(
            &lv,
            &rv,
            slab,
            stop,
            opts,
            |a, b| crate::diff::numeric::compare_mixed_f64_i128_pair(*a, *b, lmask, rmask, opts),
            ToString::to_string,
            ToString::to_string,
        ));
    }
    let lv = read_f64_slab(left, path, slab, is_scalar)?;
    let rv = read_f64_slab(right, path, slab, is_scalar)?;
    Ok(compare_slab_slice(
        &lv,
        &rv,
        slab,
        stop,
        opts,
        |a, b| compare_f64_pair(*a, *b, lmask, rmask, opts),
        ToString::to_string,
    ))
}

fn elem_byte_estimate(dtype: &NcType) -> usize {
    match dtype {
        NcType::String => 128,
        _ => dtype.size().unwrap_or(16).max(8),
    }
}

#[cfg(feature = "rayon")]
fn run_slabs(
    ctx: &SlabCompareCtx<'_>,
    slabs: &[SlabBox],
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<StatsAccumulator>> {
    use rayon::prelude::*;

    if slabs.len() <= 1 || ctx.opts.num_threads == Some(1) || ctx.stop.limit == Some(1) {
        let mut out = Vec::with_capacity(slabs.len());
        for slab in slabs {
            if ctx.stop.should_stop() {
                break;
            }
            out.push(compare_one_slab(ctx, slab)?);
        }
        return Ok(out);
    }

    let work = || {
        slabs
            .par_iter()
            .map(|slab| compare_one_slab(ctx, slab))
            .collect::<Result<Vec<_>>>()
    };
    match pool {
        Some(p) => p.install(work),
        None => work(),
    }
}

#[cfg(not(feature = "rayon"))]
fn run_slabs(ctx: &SlabCompareCtx<'_>, slabs: &[SlabBox]) -> Result<Vec<StatsAccumulator>> {
    let mut out = Vec::with_capacity(slabs.len());
    for slab in slabs {
        if ctx.stop.should_stop() {
            break;
        }
        out.push(compare_one_slab(ctx, slab)?);
    }
    Ok(out)
}

/// Stream and compare one matched variable pair using memory-bounded slabs.
pub(crate) fn compare_variable(
    left: &NcFile,
    right: &NcFile,
    matched: &MatchedVariable,
    opts: &DiffOptions,
    remaining_global: Option<usize>,
    #[cfg(feature = "rayon")] pool: Option<&rayon::ThreadPool>,
) -> Result<VariableDiffStats> {
    let shape = matched.left.shape();
    let n_elements = checked_elem_count(&shape)?;
    let elem_bytes =
        elem_byte_estimate(&matched.left.dtype).max(elem_byte_estimate(&matched.right.dtype));
    let slabs = plan_slabs(
        &shape,
        matched.left.chunk_shape(),
        matched.right.chunk_shape(),
        elem_bytes,
        opts.slab_budget_bytes,
    )?;

    let lmask = VarFillMask::from_variable(&matched.left, opts.check_fill_mask);
    let rmask = VarFillMask::from_variable(&matched.right, opts.check_fill_mask);
    let limit = effective_diff_limit(opts, remaining_global);
    let stop = StopState::new(limit);
    let ctx = SlabCompareCtx {
        left,
        right,
        matched,
        lmask: &lmask,
        rmask: &rmask,
        stop: &stop,
        opts,
    };

    #[cfg(feature = "rayon")]
    let parts = run_slabs(&ctx, &slabs, pool)?;
    #[cfg(not(feature = "rayon"))]
    let parts = run_slabs(&ctx, &slabs)?;

    let mut total = StatsAccumulator::default();
    for part in parts {
        total.merge(part, opts.record_samples);
    }
    if stop.should_stop() {
        total.truncated = true;
    }

    Ok(total.finalize(
        matched.path.clone(),
        format!("{:?}", matched.left.dtype),
        format!("{:?}", matched.right.dtype),
        shape,
        n_elements,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_state_never_overshoots_under_concurrent_claims() {
        let stop = StopState::new(Some(3));
        let accepted = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let stop_ref = &stop;
                let acc_ref = &accepted;
                scope.spawn(move || {
                    for _ in 0..100 {
                        match stop_ref.try_claim_mismatch() {
                            DiffClaim::Accepted | DiffClaim::AcceptedLimitReached => {
                                acc_ref.fetch_add(1, Ordering::Relaxed);
                            }
                            DiffClaim::RejectedLimitReached => break,
                        }
                    }
                });
            }
        });
        assert_eq!(accepted.load(Ordering::Relaxed), 3);
        assert!(stop.should_stop());
    }

    #[test]
    fn compare_slab_slice_reports_length_mismatch_and_string_estimate() {
        let slab = SlabBox {
            starts: vec![0],
            lens: vec![3],
        };
        let stop = StopState::new(None);
        let opts = DiffOptions::default();
        let acc = compare_slab_slice(
            &[1.0f64, 2.0],
            &[1.0f64, 2.0, 3.0],
            &slab,
            &stop,
            &opts,
            |a, b| eq_outcome(a == b),
            ToString::to_string,
        );
        assert_eq!(acc.n_differing, 1);
        assert!(acc.truncated);
        assert_eq!(acc.samples[0].reason, MismatchReason::LengthMismatch);
        assert!(elem_byte_estimate(&NcType::String) >= 128);
    }
}
