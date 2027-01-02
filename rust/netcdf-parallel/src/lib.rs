//! Centralized type-erased Rayon dispatch primitives shared across `netcdf-rust` crates.
//!
//! Isolates all `rayon::` usage behind `#[inline(never)]` non-generic
//! boundaries so caller monomorphizations never duplicate parallel scheduler
//! machinery. Safe callers (such as `hdf5-writer` and `netcdf-nczarr`) enable
//! only the `rayon` feature and compile this crate under `#![forbid(unsafe_code)]`;
//! readers that need lock-free `MaybeUninit` output slots opt into `unsafe-slots`.

#![cfg_attr(not(feature = "unsafe-slots"), forbid(unsafe_code))]

#[cfg(feature = "rayon")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "rayon")]
use std::sync::Mutex;

#[cfg(feature = "rayon")]
pub use rayon::{ThreadPool, ThreadPoolBuildError};

#[cfg(all(feature = "rayon", feature = "unsafe-slots"))]
mod slots;
#[cfg(all(feature = "rayon", feature = "unsafe-slots"))]
pub use slots::{
    par_for_each_uninit_byte_chunk_mut, par_map_indexed, par_try_map_in_pool, par_try_map_indexed,
    SendSlicePtr, SlotGuard,
};

/// Return the active Rayon thread-pool width (`1` or more).
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// Return the active thread-pool width (`1` when compiled without `rayon`).
#[cfg(not(feature = "rayon"))]
#[inline]
pub fn current_num_threads() -> usize {
    1
}

/// Build a dedicated Rayon thread pool with `num_threads` workers.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn build_pool(num_threads: usize) -> Result<ThreadPool, ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
}

/// Execute `f` inside `pool`.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn run_in_pool_erased(pool: &ThreadPool, f: &mut (dyn FnMut() + Send)) {
    pool.install(f);
}

/// Broadcast `run_consumer` across at most `max_consumers` active pool threads.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn broadcast_bounded_consumers(max_consumers: usize, run_consumer: &(dyn Fn() + Sync)) {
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

/// Spawn `n_workers` concurrent tasks on the active Rayon pool, passing each
/// worker its `0..n_workers` index (`0` runs on the calling thread).
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn par_run_workers(n_workers: usize, worker: &(dyn Fn(usize) + Sync)) {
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

/// Execute `f(idx)` for every `idx` in `0..len` across the active Rayon pool.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn par_for_each_index(len: usize, f: &(dyn Fn(usize) + Sync)) {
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
    par_run_workers(n_workers, &|_| loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= len {
            break;
        }
        f(idx);
    });
}

/// Execute `step(idx)` for `0..len` across the active Rayon pool, stopping
/// early when any invocation returns `false`.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn par_try_for_each_bool(len: usize, step: &(dyn Fn(usize) -> bool + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        let _ = step(0);
        return;
    }
    let n_workers = current_num_threads().min(len);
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
    par_run_workers(n_workers, &|_| loop {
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

/// Execute `step(chunk_idx, chunk)` over mutable byte chunks of `dst` across
/// the active Rayon pool, stopping early when any invocation returns `false`.
#[cfg(feature = "rayon")]
#[inline(never)]
pub fn par_try_for_each_byte_chunk_mut_bool(
    dst: &mut [u8],
    chunk_bytes: usize,
    step: &(dyn Fn(usize, &mut [u8]) -> bool + Sync),
) {
    if dst.is_empty() {
        return;
    }
    use rayon::prelude::*;
    let _ = dst
        .par_chunks_mut(chunk_bytes.max(1))
        .enumerate()
        .try_for_each(|(idx, slice)| if step(idx, slice) { Ok(()) } else { Err(()) });
}

/// Run `n_workers` fallible worker tasks, capturing the first error and
/// signaling peers via the shared `aborted` flag.
#[cfg(feature = "rayon")]
pub fn par_try_run_workers<E: Send>(
    n_workers: usize,
    worker: &(dyn Fn(usize, &AtomicBool) -> Result<(), E> + Sync),
) -> Result<(), E> {
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);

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

/// Claim indices from `next` up to `end` until exhausted, `aborted` is set,
/// or `step(idx)` returns an error.
#[cfg(feature = "rayon")]
pub fn claim_range_loop<E>(
    end: usize,
    next: &AtomicUsize,
    aborted: &AtomicBool,
    step: &mut dyn FnMut(usize) -> Result<(), E>,
) -> Result<(), E> {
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

/// Execute fallible `f(idx)` across `0..len` in parallel, returning the first
/// error and aborting remaining work.
#[cfg(feature = "rayon")]
pub fn par_try_for_each_index<E: Send>(
    len: usize,
    f: &(dyn Fn(usize) -> Result<(), E> + Sync),
) -> Result<(), E> {
    if len == 0 {
        return Ok(());
    }
    if len == 1 {
        return f(0);
    }
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    par_try_for_each_bool(len, &|idx| match f(idx) {
        Ok(()) => true,
        Err(err) => {
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            false
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// Execute `f(chunk_idx, chunk)` over mutable byte chunks of `dst` in parallel.
#[cfg(feature = "rayon")]
pub fn par_for_each_byte_chunk_mut(
    dst: &mut [u8],
    chunk_bytes: usize,
    f: &(dyn Fn(usize, &mut [u8]) + Sync),
) {
    par_try_for_each_byte_chunk_mut_bool(dst, chunk_bytes, &|idx, slice| {
        f(idx, slice);
        true
    });
}

/// Fallible callback type for [`par_try_for_each_byte_chunk_mut`].
#[cfg(feature = "rayon")]
pub type TryByteChunkFn<'a, E> = dyn Fn(usize, &mut [u8]) -> Result<(), E> + Sync + 'a;

/// Execute fallible `f(chunk_idx, chunk)` over mutable byte chunks of `dst` in
/// parallel, returning the first error and aborting remaining chunks.
#[cfg(feature = "rayon")]
pub fn par_try_for_each_byte_chunk_mut<E: Send>(
    dst: &mut [u8],
    chunk_bytes: usize,
    f: &TryByteChunkFn<'_, E>,
) -> Result<(), E> {
    if dst.is_empty() {
        return Ok(());
    }
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    par_try_for_each_byte_chunk_mut_bool(dst, chunk_bytes, &|idx, slice| match f(idx, slice) {
        Ok(()) => true,
        Err(err) => {
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            false
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// Evaluate `work(&mut scratch, idx)` across `start..end` using one
/// thread-local scratch state per Rayon worker, preserving exact input order.
#[cfg(feature = "rayon")]
pub fn par_map_indexed_with_scratch<S, T, E>(
    start: usize,
    end: usize,
    init_scratch: &(dyn Fn() -> S + Sync),
    work: &(dyn Fn(&mut S, usize) -> Result<T, E> + Sync),
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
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

/// Evaluate fallible `f(idx)` across `0..len` in parallel without `unsafe`
/// code, preserving exact input order.
#[cfg(feature = "rayon")]
pub fn par_try_map_indexed_safe<T: Send, E: Send>(
    len: usize,
    f: &(dyn Fn(usize) -> Result<T, E> + Sync),
) -> Result<Vec<T>, E> {
    par_map_indexed_with_scratch(0, len, &|| (), &|(), idx| f(idx))
}

/// Evaluate fallible `f(item)` across owned `items` in parallel without
/// `unsafe` code, preserving exact input order.
#[cfg(feature = "rayon")]
pub fn par_try_map_vec<T: Send, U: Send, E: Send>(
    items: Vec<T>,
    f: &(dyn Fn(T) -> Result<U, E> + Sync),
    on_slot_consumed: &(dyn Fn() -> E + Sync),
) -> Result<Vec<U>, E> {
    let len = items.len();
    if len == 0 {
        return Ok(Vec::new());
    }
    let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|v| Mutex::new(Some(v))).collect();
    par_try_map_indexed_safe(len, &|idx| {
        let item = slots
            .get(idx)
            .and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take())
            .ok_or_else(on_slot_consumed)?;
        f(item)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_num_threads_is_positive() {
        assert!(current_num_threads() >= 1);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn safe_dispatch_primitives_preserve_order_and_abort_on_error() {
        let mut bytes = vec![0u8; 64];
        par_for_each_byte_chunk_mut(&mut bytes, 8, &|chunk_idx, slice| {
            slice.fill(u8::try_from(chunk_idx).unwrap_or(0));
        });
        for (chunk_idx, chunk) in bytes.chunks(8).enumerate() {
            assert!(chunk.iter().all(|&b| usize::from(b) == chunk_idx));
        }

        let mapped = par_map_indexed_with_scratch::<usize, usize, &'static str>(
            10,
            42,
            &|| 3usize,
            &|scratch, idx| {
                *scratch += 1;
                Ok(idx * 2)
            },
        )
        .unwrap();
        let expected: Vec<usize> = (10..42).map(|i| i * 2).collect();
        assert_eq!(mapped, expected);

        let safe_mapped =
            par_try_map_indexed_safe::<usize, &'static str>(25, &|idx| Ok(idx + 1)).unwrap();
        assert_eq!(safe_mapped, (1..=25).collect::<Vec<_>>());

        let vec_mapped = par_try_map_vec::<usize, usize, &'static str>(
            (0..20).collect(),
            &|v| Ok(v * 3),
            &|| "consumed",
        )
        .unwrap();
        assert_eq!(vec_mapped, (0..20).map(|v| v * 3).collect::<Vec<_>>());

        let err = par_try_for_each_index::<&'static str>(32, &|idx| {
            if idx == 7 {
                Err("boom")
            } else {
                Ok(())
            }
        });
        assert_eq!(err, Err("boom"));

        let chunk_err =
            par_try_for_each_byte_chunk_mut::<&'static str>(&mut bytes, 8, &|chunk_idx, _| {
                if chunk_idx == 3 {
                    Err("chunk-err")
                } else {
                    Ok(())
                }
            });
        assert_eq!(chunk_err, Err("chunk-err"));
    }

    #[cfg(all(feature = "rayon", feature = "unsafe-slots"))]
    #[test]
    fn unsafe_slots_drop_initialized_entries_on_error() {
        use std::mem::MaybeUninit;
        use std::sync::Arc;

        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }

        let created = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let created_ref = Arc::clone(&created);
        let dropped_ref = Arc::clone(&dropped);

        let pool = build_pool(4).unwrap();
        let res = par_try_map_in_pool::<DropCounter, &'static str>(
            Some(&pool),
            32,
            &|idx| {
                if idx == 15 {
                    Err("fail")
                } else {
                    created_ref.fetch_add(1, Ordering::AcqRel);
                    Ok(DropCounter(Arc::clone(&dropped_ref)))
                }
            },
            &|| "not-executed",
        );
        assert!(res.is_err());
        assert_eq!(
            created.load(Ordering::Acquire),
            dropped.load(Ordering::Acquire)
        );

        let values = par_map_indexed(16, &|idx| idx * idx);
        assert_eq!(values, (0..16).map(|i| i * i).collect::<Vec<_>>());

        let mut uninit = vec![MaybeUninit::<u8>::uninit(); 32];
        par_for_each_uninit_byte_chunk_mut(&mut uninit, 8, &|chunk| {
            for b in chunk {
                b.write(0x5a);
            }
        });
        for b in &uninit {
            // SAFETY: every element in `uninit` was written above.
            assert_eq!(unsafe { b.assume_init() }, 0x5a);
        }
    }
}
