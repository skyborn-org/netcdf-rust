//! Opt-in `unsafe` parallel output-slot helpers gated behind the `unsafe-slots`
//! feature.
//!
//! Contains zero direct `rayon::` calls; all scheduling delegates to the
//! `#[inline(never)]` primitives in the crate root.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ThreadPool;

/// Raw pointer + length wrapper for sharing strictly disjoint mutable subranges
/// of a caller-owned slice across parallel worker tasks.
#[derive(Clone, Copy)]
pub struct SendSlicePtr<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> SendSlicePtr<T> {
    /// Construct a `SendSlicePtr` from an exclusively borrowed slice.
    #[inline]
    pub fn new(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Return the underlying mutable pointer.
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Return the element count of the underlying slice.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the underlying slice is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// SAFETY: `SendSlicePtr` is only shared across worker tasks for strictly
// disjoint subranges while the underlying slice remains uniquely borrowed on
// the caller frame.
unsafe impl<T: Send> Send for SendSlicePtr<T> {}

// SAFETY: same disjoint-range and lifetime contract as `Send` above.
unsafe impl<T: Send> Sync for SendSlicePtr<T> {}

/// Execute `f(chunk)` over disjoint mutable chunks of an uninitialized byte
/// slice in parallel.
#[inline(never)]
pub fn par_for_each_uninit_byte_chunk_mut(
    dst: &mut [MaybeUninit<u8>],
    chunk_bytes: usize,
    f: &(dyn Fn(&mut [MaybeUninit<u8>]) + Sync),
) {
    if dst.is_empty() {
        return;
    }
    let step = chunk_bytes.max(1);
    let n_chunks = dst.len().div_ceil(step);
    let slice = SendSlicePtr::new(dst);
    crate::par_for_each_index(n_chunks, &|cidx| {
        let start = cidx * step;
        let len = (slice.len() - start).min(step);
        // SAFETY: `dst` outlives `par_for_each_index`, and distinct `cidx`
        // values cover strictly disjoint element subranges within
        // `0..slice.len()`.
        let chunk = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().add(start), len) };
        f(chunk);
    });
}

/// Drop-safe parallel output buffer backed by `MaybeUninit<T>` slots.
///
/// Tracks per-slot initialization so partial progress is cleanly dropped if a
/// worker returns an error or panics.
pub struct SlotGuard<T: Send> {
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    ready: Vec<AtomicBool>,
}

// SAFETY: Concurrent workers only write strictly disjoint indices claimed from
// an atomic counter, and `T: Send`.
unsafe impl<T: Send> Sync for SlotGuard<T> {}

impl<T: Send> SlotGuard<T> {
    /// Allocate `len` uninitialized output slots.
    pub fn new(len: usize) -> Self {
        let mut slots = Vec::with_capacity(len);
        let mut ready = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
            ready.push(AtomicBool::new(false));
        }
        Self { slots, ready }
    }

    /// Initialize slot `idx` with `val`.
    ///
    /// # Safety
    /// Caller must ensure each `idx < len` is written at most once across all
    /// threads.
    #[inline]
    pub unsafe fn write_slot(&self, idx: usize, val: T) {
        if let (Some(slot), Some(ready)) = (self.slots.get(idx), self.ready.get(idx)) {
            // SAFETY: caller guarantees exclusive access to `idx` before
            // marking `ready`.
            unsafe {
                (*slot.get()).write(val);
            }
            ready.store(true, Ordering::Release);
        }
    }

    /// Consume the guard and return the initialized `Vec<T>`.
    ///
    /// # Safety
    /// Caller must ensure every slot in `0..len` was initialized via
    /// [`SlotGuard::write_slot`] before calling `into_vec`.
    pub unsafe fn into_vec(mut self) -> Vec<T> {
        let slots = std::mem::take(&mut self.slots);
        self.ready.clear();
        let mut out = Vec::with_capacity(slots.len());
        for cell in slots {
            // SAFETY: caller guarantees all `0..len` slots were initialized
            // before `into_vec`.
            out.push(unsafe { cell.into_inner().assume_init() });
        }
        out
    }
}

impl<T: Send> Drop for SlotGuard<T> {
    fn drop(&mut self) {
        for (slot, ready) in self.slots.iter_mut().zip(self.ready.iter_mut()) {
            if *ready.get_mut() {
                *ready.get_mut() = false;
                // SAFETY: `ready` is true iff `slot` was written, and `&mut self`
                // guarantees exclusive access during `Drop`.
                unsafe {
                    slot.get_mut().assume_init_drop();
                }
            }
        }
    }
}

/// Evaluate infallible `f(idx)` across `0..len` in parallel using lock-free
/// `MaybeUninit` output slots, preserving exact input order.
pub fn par_map_indexed<T: Send>(len: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![f(0)];
    }
    if crate::current_num_threads().min(len) <= 1 {
        return (0..len).map(f).collect();
    }
    let guard = SlotGuard::new(len);
    crate::par_for_each_index(len, &|idx| {
        let val = f(idx);
        // SAFETY: `par_for_each_index` visits each `idx in 0..len` strictly once.
        unsafe {
            guard.write_slot(idx, val);
        }
    });
    // SAFETY: `par_for_each_index` visited every `idx in 0..len` without error.
    unsafe { guard.into_vec() }
}

/// Evaluate fallible `f(idx)` across `0..len` in parallel using lock-free
/// `MaybeUninit` output slots, preserving exact input order and dropping any
/// initialized slots on error.
pub fn par_try_map_indexed<T: Send, E: Send>(
    len: usize,
    f: &(dyn Fn(usize) -> Result<T, E> + Sync),
) -> Result<Vec<T>, E> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len == 1 {
        return Ok(vec![f(0)?]);
    }
    if crate::current_num_threads().min(len) <= 1 {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            out.push(f(idx)?);
        }
        return Ok(out);
    }
    let guard = SlotGuard::<T>::new(len);
    crate::par_try_for_each_index(len, &|idx| {
        let val = f(idx)?;
        // SAFETY: `par_try_for_each_index` visits each `idx in 0..len` at most once.
        unsafe {
            guard.write_slot(idx, val);
        }
        Ok(())
    })?;
    // SAFETY: `par_try_for_each_index` returned `Ok(())`, so every slot in
    // `0..len` was initialized exactly once.
    Ok(unsafe { guard.into_vec() })
}

/// Evaluate fallible `f(idx)` across `0..len` in parallel, optionally inside
/// `pool`.
pub fn par_try_map_in_pool<T: Send, E: Send>(
    pool: Option<&ThreadPool>,
    len: usize,
    f: &(dyn Fn(usize) -> Result<T, E> + Sync),
    on_not_executed: &(dyn Fn() -> E + Sync),
) -> Result<Vec<T>, E> {
    match pool {
        Some(p) => {
            let mut out: Option<Result<Vec<T>, E>> = None;
            crate::run_in_pool_erased(p, &mut || {
                out = Some(par_try_map_indexed(len, f));
            });
            out.unwrap_or_else(|| Err(on_not_executed()))
        }
        None => par_try_map_indexed(len, f),
    }
}
