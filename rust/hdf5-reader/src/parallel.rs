//! Centralized type-erased Rayon dispatch primitives for `hdf5-reader`.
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

/// Execute `f` inside `pool`.
#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn run_in_pool_erased(pool: &ThreadPool, f: &mut (dyn FnMut() + Send)) {
    pool.install(f);
}

/// Broadcast `run_consumer` across at most `max_consumers` active pool threads.
#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn broadcast_bounded_consumers(max_consumers: usize, run_consumer: &(dyn Fn() + Sync)) {
    let active_threads = rayon::current_num_threads();
    if max_consumers > 1 && active_threads > 1 {
        let active_consumers = AtomicUsize::new(0);
        rayon::broadcast(|_| {
            if active_consumers.fetch_add(1, Ordering::AcqRel) < max_consumers {
                run_consumer();
            }
        });
    } else {
        run_consumer();
    }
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
pub(crate) fn par_for_each_index(len: usize, f: &(dyn Fn(usize) + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        f(0);
        return;
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            f(idx);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    par_run_workers(n_workers, &|| loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= len {
            break;
        }
        f(idx);
    });
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_try_for_each_index(
    len: usize,
    f: &(dyn Fn(usize) -> Result<()> + Sync),
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if len == 1 {
        return f(0);
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            f(idx)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    par_run_workers(n_workers, &|| loop {
        if aborted.load(Ordering::Acquire) {
            break;
        }
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= len {
            break;
        }
        if let Err(err) = f(idx) {
            aborted.store(true, Ordering::Release);
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            break;
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

#[cfg(feature = "rayon")]
#[derive(Clone, Copy)]
struct SendSlicePtr<T> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "rayon")]
impl<T> SendSlicePtr<T> {
    #[inline]
    fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

#[cfg(feature = "rayon")]
// SAFETY: `SendSlicePtr` is only shared across worker tasks for strictly disjoint
// subranges while the underlying slice remains uniquely borrowed on the caller frame.
unsafe impl<T: Send> Send for SendSlicePtr<T> {}

#[cfg(feature = "rayon")]
// SAFETY: same disjoint-range and lifetime contract as `Send` above.
unsafe impl<T: Send> Sync for SendSlicePtr<T> {}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_for_each_byte_chunk_mut(
    dst: &mut [u8],
    chunk_bytes: usize,
    f: &(dyn Fn(&mut [u8]) + Sync),
) {
    if dst.is_empty() {
        return;
    }
    let step = chunk_bytes.max(1);
    let n_chunks = dst.len().div_ceil(step);
    let slice = SendSlicePtr {
        ptr: dst.as_mut_ptr(),
        len: dst.len(),
    };
    par_for_each_index(n_chunks, &|cidx| {
        let start = cidx * step;
        let len = (slice.len() - start).min(step);
        // SAFETY: `dst` outlives `par_for_each_index`, and distinct `cidx` values
        // cover strictly disjoint byte subranges within `0..slice.len()`.
        let chunk = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().add(start), len) };
        f(chunk);
    });
}

#[cfg(feature = "rayon")]
#[inline(never)]
pub(crate) fn par_for_each_uninit_byte_chunk_mut(
    dst: &mut [MaybeUninit<u8>],
    chunk_bytes: usize,
    f: &(dyn Fn(&mut [MaybeUninit<u8>]) + Sync),
) {
    if dst.is_empty() {
        return;
    }
    let step = chunk_bytes.max(1);
    let n_chunks = dst.len().div_ceil(step);
    let slice = SendSlicePtr {
        ptr: dst.as_mut_ptr(),
        len: dst.len(),
    };
    par_for_each_index(n_chunks, &|cidx| {
        let start = cidx * step;
        let len = (slice.len() - start).min(step);
        // SAFETY: `dst` outlives `par_for_each_index`, and distinct `cidx` values
        // cover strictly disjoint byte subranges within `0..slice.len()`.
        let chunk = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().add(start), len) };
        f(chunk);
    });
}

#[cfg(feature = "rayon")]
struct SyncUnsafeSlots<T>(Vec<UnsafeCell<MaybeUninit<T>>>);

#[cfg(feature = "rayon")]
// SAFETY: Concurrent workers write strictly disjoint indices claimed from
// `par_try_for_each_index` (`AtomicUsize::fetch_add(1)`), and `T: Send`.
unsafe impl<T: Send> Sync for SyncUnsafeSlots<T> {}

#[cfg(feature = "rayon")]
struct InitializedGuard<T: Send> {
    slots: SyncUnsafeSlots<T>,
    init_flags: Vec<AtomicBool>,
}

#[cfg(feature = "rayon")]
impl<T: Send> InitializedGuard<T> {
    fn new(len: usize) -> Self {
        let mut slots = Vec::with_capacity(len);
        let mut init_flags = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
            init_flags.push(AtomicBool::new(false));
        }
        Self {
            slots: SyncUnsafeSlots(slots),
            init_flags,
        }
    }

    /// # Safety
    /// Caller must ensure each `idx < len` is written at most once across all threads.
    #[inline]
    unsafe fn write_slot(&self, idx: usize, val: T) {
        if let (Some(cell), Some(flag)) = (self.slots.0.get(idx), self.init_flags.get(idx)) {
            // SAFETY: caller guarantees exclusive access to `idx` before marking `flag`.
            unsafe {
                (*cell.get()).write(val);
            }
            flag.store(true, Ordering::Release);
        }
    }

    fn into_vec(mut self) -> Vec<T> {
        let slots = std::mem::take(&mut self.slots.0);
        self.init_flags.clear();
        let mut out = Vec::with_capacity(slots.len());
        for cell in slots {
            // SAFETY: every slot in `0..len` was initialized before `into_vec`.
            out.push(unsafe { cell.into_inner().assume_init() });
        }
        out
    }
}

#[cfg(feature = "rayon")]
impl<T: Send> Drop for InitializedGuard<T> {
    fn drop(&mut self) {
        for (cell, flag) in self.slots.0.iter_mut().zip(self.init_flags.iter_mut()) {
            if *flag.get_mut() {
                *flag.get_mut() = false;
                // SAFETY: `flag` is true only after `cell` was initialized, and `&mut self`
                // guarantees exclusive access during `Drop`.
                unsafe {
                    cell.get_mut().assume_init_drop();
                }
            }
        }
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
    if current_num_threads().min(len) <= 1 {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            out.push(f(idx)?);
        }
        return Ok(out);
    }
    let guard = InitializedGuard::<T>::new(len);
    par_try_for_each_index(len, &|idx| {
        let val = f(idx)?;
        // SAFETY: `par_try_for_each_index` visits each `idx in 0..len` at most once.
        unsafe {
            guard.write_slot(idx, val);
        }
        Ok(())
    })?;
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
