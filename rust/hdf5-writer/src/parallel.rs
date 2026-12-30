//! Centralized type-erased Rayon dispatch primitives for `hdf5-writer`.
//!
//! Preserves `#![forbid(unsafe_code)]` while isolating all `rayon::` usage
//! behind `#[inline(never)]` non-generic boundaries.

#[cfg(feature = "rayon")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "rayon")]
use std::sync::Mutex;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[cfg(feature = "rayon")]
use crate::{Error, Result};

/// Return the active Rayon thread-pool width (`1` when compiled without `rayon`).
#[inline]
pub(crate) fn current_num_threads() -> usize {
    #[cfg(feature = "rayon")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "rayon"))]
    {
        1
    }
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_run_workers(n_workers: usize, worker: &(dyn Fn(usize) + Sync)) {
    if n_workers <= 1 {
        worker(0);
        return;
    }
    rayon::scope(|scope| {
        for worker_id in 1..n_workers {
            scope.spawn(move |_| worker(worker_id));
        }
        worker(0);
    });
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_try_for_each_byte_chunk_mut(
    dst: &mut [u8],
    chunk_bytes: usize,
    f: &(dyn Fn(usize, &mut [u8]) -> Result<()> + Sync),
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    dst.par_chunks_mut(chunk_bytes.max(1))
        .enumerate()
        .try_for_each(|(idx, slice)| f(idx, slice))
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_for_each_byte_chunk_mut(
    dst: &mut [u8],
    chunk_bytes: usize,
    f: &(dyn Fn(usize, &mut [u8]) + Sync),
) {
    let _ = par_try_for_each_byte_chunk_mut(dst, chunk_bytes, &|idx, slice| {
        f(idx, slice);
        Ok(())
    });
}

#[cfg(feature = "rayon")]
#[inline(never)]
fn par_try_run_workers(
    n_workers: usize,
    worker: &(dyn Fn(usize, &AtomicBool) -> Result<()> + Sync),
) -> Result<()> {
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);

    par_run_workers(n_workers, &|worker_id| {
        if let Err(err) = worker(worker_id, &aborted) {
            aborted.store(true, Ordering::Release);
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

#[cfg(feature = "rayon")]
#[inline(never)]
fn claim_range_loop(
    end: usize,
    next: &AtomicUsize,
    aborted: &AtomicBool,
    step: &mut dyn FnMut(usize) -> Result<()>,
) -> Result<()> {
    loop {
        if aborted.load(Ordering::Acquire) {
            return Ok(());
        }
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= end {
            return Ok(());
        }
        step(idx)?;
    }
}

/// Evaluate `work(&mut scratch, idx)` across `start..end` using one thread-local
/// scratch state per Rayon worker, preserving exact input order.
#[cfg(feature = "rayon")]
pub(crate) fn par_map_indexed_with_scratch<S, T>(
    start: usize,
    end: usize,
    init_scratch: &(dyn Fn() -> S + Sync),
    work: &(dyn Fn(&mut S, usize) -> Result<T> + Sync),
) -> Result<Vec<T>>
where
    T: Send,
{
    let count = end.saturating_sub(start);
    if count == 0 {
        return Ok(Vec::new());
    }
    let n_workers = current_num_threads().min(count);
    if n_workers <= 1 {
        let mut scratch = init_scratch();
        let mut results = Vec::with_capacity(count);
        for idx in start..end {
            results.push(work(&mut scratch, idx)?);
        }
        return Ok(results);
    }

    let next = AtomicUsize::new(start);
    let buckets: Vec<Mutex<Vec<(usize, T)>>> =
        (0..n_workers).map(|_| Mutex::new(Vec::new())).collect();

    par_try_run_workers(n_workers, &|worker_id, aborted| {
        let mut scratch = init_scratch();
        let mut local: Vec<(usize, T)> = Vec::new();
        let res = claim_range_loop(end, &next, aborted, &mut |idx| {
            let val = work(&mut scratch, idx)?;
            local.push((idx - start, val));
            Ok(())
        });
        drop(scratch);
        if res.is_ok() && !aborted.load(Ordering::Acquire) {
            if let Some(bucket) = buckets.get(worker_id) {
                let mut guard = bucket.lock().unwrap_or_else(|e| e.into_inner());
                *guard = local;
            }
        }
        res
    })?;

    let mut ordered: Vec<Option<T>> = Vec::with_capacity(count);
    ordered.resize_with(count, || None);
    for bucket in buckets {
        let items = bucket.into_inner().unwrap_or_else(|e| e.into_inner());
        for (rel_idx, val) in items {
            if let Some(slot) = ordered.get_mut(rel_idx) {
                *slot = Some(val);
            }
        }
    }
    Ok(ordered.into_iter().flatten().collect())
}
