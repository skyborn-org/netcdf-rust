//! Centralized type-erased Rayon dispatch primitives for `netcdf-reader`.
//!
//! Isolates all `rayon::` usage behind `#[inline(never)]` non-generic
//! boundaries so caller monomorphizations never duplicate parallel scheduler
//! machinery.

#[cfg(feature = "rayon")]
use std::cell::UnsafeCell;
#[cfg(feature = "rayon")]
use std::mem::MaybeUninit;
#[cfg(feature = "rayon")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "rayon")]
use std::sync::Mutex;

#[cfg(feature = "rayon")]
pub use rayon::ThreadPool;

#[cfg(feature = "rayon")]
use crate::error::{Error, Result};

/// Return the active Rayon thread-pool width (`1` when compiled without `rayon`).
#[inline]
pub(crate) fn active_rayon_threads() -> usize {
    #[cfg(feature = "rayon")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "rayon"))]
    {
        1
    }
}

/// Build a dedicated Rayon thread pool with `num_threads` workers.
#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn build_pool(num_threads: usize) -> Result<ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|e| Error::InvalidData(format!("failed to build rayon pool: {e}")))
}

/// Execute `f` inside `pool`.
#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn run_in_pool_erased(pool: &ThreadPool, f: &mut (dyn FnMut() + Send)) {
    pool.install(f);
}

#[cfg(feature = "rayon")]
#[inline(never)]
fn par_run_workers(n_workers: usize, worker: &(dyn Fn() + Sync)) {
    if n_workers <= 1 {
        worker();
        return;
    }
    rayon::scope(|scope| {
        for _ in 1..n_workers {
            scope.spawn(|_| worker());
        }
        worker();
    });
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_try_for_each_bool(len: usize, step: &(dyn Fn(usize) -> bool + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        let _ = step(0);
        return;
    }
    let n_workers = active_rayon_threads().min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            if !step(idx) {
                break;
            }
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    par_run_workers(n_workers, &|| loop {
        if aborted.load(Ordering::Acquire) {
            break;
        }
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= len {
            break;
        }
        if !step(idx) {
            aborted.store(true, Ordering::Release);
            break;
        }
    });
}

#[cfg(feature = "rayon")]
struct SlotGuard<T: Send> {
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    ready: Vec<AtomicBool>,
}

#[cfg(feature = "rayon")]
// SAFETY: Concurrent workers only write strictly disjoint indices claimed from
// `AtomicUsize::fetch_add(1)` inside `par_try_for_each_bool`, and `T: Send`.
unsafe impl<T: Send> Sync for SlotGuard<T> {}

#[cfg(feature = "rayon")]
impl<T: Send> SlotGuard<T> {
    fn new(len: usize) -> Self {
        Self {
            slots: (0..len)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
            ready: (0..len).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    /// # Safety
    /// Caller must ensure each `idx < len` is written at most once across all threads.
    #[inline]
    unsafe fn write_slot(&self, idx: usize, val: T) {
        if let (Some(slot), Some(ready)) = (self.slots.get(idx), self.ready.get(idx)) {
            // SAFETY: caller guarantees exclusive access to `idx` before marking `ready`.
            unsafe { (*slot.get()).write(val) };
            ready.store(true, Ordering::Release);
        }
    }

    fn into_vec(mut self) -> Vec<T> {
        let slots = std::mem::take(&mut self.slots);
        self.ready.clear();
        let mut out = Vec::with_capacity(slots.len());
        for cell in slots {
            // SAFETY: all `0..len` slots were initialized before `into_vec`.
            out.push(unsafe { cell.into_inner().assume_init() });
        }
        out
    }
}

#[cfg(feature = "rayon")]
impl<T: Send> Drop for SlotGuard<T> {
    fn drop(&mut self) {
        for (slot, ready) in self.slots.iter_mut().zip(self.ready.iter_mut()) {
            if *ready.get_mut() {
                *ready.get_mut() = false;
                // SAFETY: `ready` is true iff `slot` was written, and `&mut self` is exclusive.
                unsafe { slot.get_mut().assume_init_drop() };
            }
        }
    }
}

#[cfg(feature = "rayon")]
pub(crate) fn par_map_indexed<T: Send>(len: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![f(0)];
    }
    if active_rayon_threads().min(len) <= 1 {
        return (0..len).map(f).collect();
    }
    let guard = SlotGuard::new(len);
    par_try_for_each_bool(len, &|idx| {
        let val = f(idx);
        // SAFETY: `par_try_for_each_bool` visits each `idx in 0..len` strictly once.
        unsafe { guard.write_slot(idx, val) };
        true
    });
    guard.into_vec()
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
    if active_rayon_threads().min(len) <= 1 {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            out.push(f(idx)?);
        }
        return Ok(out);
    }
    let guard = SlotGuard::new(len);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    par_try_for_each_bool(len, &|idx| match f(idx) {
        Ok(val) => {
            // SAFETY: `par_try_for_each_bool` visits each `idx in 0..len` at most once.
            unsafe { guard.write_slot(idx, val) };
            true
        }
        Err(err) => {
            let mut err_guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if err_guard.is_none() {
                *err_guard = Some(err);
            }
            false
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(guard.into_vec())
}

#[cfg(feature = "rayon")]
pub(crate) fn par_try_map_in_pool<T: Send>(
    pool: Option<&ThreadPool>,
    len: usize,
    f: &(dyn Fn(usize) -> Result<T> + Sync),
) -> Result<Vec<T>> {
    match pool {
        Some(p) => {
            let mut out: Option<Result<Vec<T>>> = None;
            run_in_pool_erased(p, &mut || {
                out = Some(par_try_map_indexed(len, f));
            });
            out.unwrap_or_else(|| {
                Err(Error::InvalidData(
                    "thread pool task did not execute".into(),
                ))
            })
        }
        None => par_try_map_indexed(len, f),
    }
}
