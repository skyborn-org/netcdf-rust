//! Centralized type-erased Rayon dispatch primitives for `netcdf-nczarr`.
//!
//! Preserves `#![forbid(unsafe_code)]` while isolating all `rayon::` usage
//! behind `#[inline(never)]` non-generic boundaries.

#[cfg(feature = "rayon")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "rayon")]
use std::sync::Mutex;

#[cfg(feature = "rayon")]
use crate::error::{Error, Result};

#[cfg(feature = "rayon")]
#[inline(never)]
fn par_run_workers(n_workers: usize, worker: &(dyn Fn(usize) + Sync)) {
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
    len: usize,
    next: &AtomicUsize,
    aborted: &AtomicBool,
    step: &mut dyn FnMut(usize) -> Result<()>,
) -> Result<()> {
    loop {
        if aborted.load(Ordering::Acquire) {
            return Ok(());
        }
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= len {
            return Ok(());
        }
        step(idx)?;
    }
}

#[cfg(feature = "rayon")]
pub(crate) fn par_try_map_indexed<T: Send>(
    len: usize,
    f: &(dyn Fn(usize) -> Result<T> + Sync),
) -> Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len == 1 {
        return Ok(vec![f(0)?]);
    }
    let n_workers = rayon::current_num_threads().max(1).min(len);
    if n_workers <= 1 {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            out.push(f(idx)?);
        }
        return Ok(out);
    }

    let next = AtomicUsize::new(0);
    let buckets: Vec<Mutex<Vec<(usize, T)>>> =
        (0..n_workers).map(|_| Mutex::new(Vec::new())).collect();

    par_try_run_workers(n_workers, &|worker_id, aborted| {
        let mut local: Vec<(usize, T)> = Vec::new();
        let res = claim_range_loop(len, &next, aborted, &mut |idx| {
            let val = f(idx)?;
            local.push((idx, val));
            Ok(())
        });
        if res.is_ok() && !aborted.load(Ordering::Acquire) {
            if let Some(bucket) = buckets.get(worker_id) {
                let mut guard = bucket.lock().unwrap_or_else(|e| e.into_inner());
                *guard = local;
            }
        }
        res
    })?;

    let mut ordered: Vec<Option<T>> = Vec::with_capacity(len);
    ordered.resize_with(len, || None);
    for bucket in buckets {
        let items = bucket.into_inner().unwrap_or_else(|e| e.into_inner());
        for (idx, val) in items {
            if let Some(slot) = ordered.get_mut(idx) {
                *slot = Some(val);
            }
        }
    }
    Ok(ordered.into_iter().flatten().collect())
}

#[cfg(feature = "rayon")]
pub(crate) fn par_try_map_vec<T: Send, U: Send>(
    items: Vec<T>,
    f: &(dyn Fn(T) -> Result<U> + Sync),
) -> Result<Vec<U>> {
    let len = items.len();
    if len == 0 {
        return Ok(Vec::new());
    }
    let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|v| Mutex::new(Some(v))).collect();
    par_try_map_indexed(len, &|idx| {
        let item = slots
            .get(idx)
            .and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take())
            .ok_or_else(|| Error::InvalidShape("parallel work slot already consumed".into()))?;
        f(item)
    })
}
