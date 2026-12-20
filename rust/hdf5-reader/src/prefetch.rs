//! Bounded producer-consumer prefetch pipeline decoupling storage I/O
//! concurrency (`io_concurrency`) from CPU decode concurrency (`compute_threads`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "rayon")]
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

struct QueueState<T> {
    items: VecDeque<(T, usize)>,
    in_flight_bytes: usize,
    closed: bool,
    aborted: bool,
}

/// Memory-bounded FIFO queue enforcing a strict byte ceiling via backpressure.
///
/// Bytes remain accounted against `max_bytes` from producer push until the
/// consumer drops the returned [`QueuePermit`] after decoding finishes, so peak
/// raw-compressed RSS stays bounded end-to-end. A single item larger than
/// `max_bytes` is admitted once the queue drains to zero bytes so callers
/// never deadlock on oversized chunks.
pub struct BoundedByteQueue<T> {
    max_bytes: usize,
    state: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

/// RAII token releasing an item's byte reservation back to [`BoundedByteQueue`].
pub struct QueuePermit<'a, T> {
    queue: &'a BoundedByteQueue<T>,
    bytes: usize,
}

impl<T> Drop for QueuePermit<'_, T> {
    fn drop(&mut self) {
        let mut state = self.queue.state.lock();
        state.in_flight_bytes = state.in_flight_bytes.saturating_sub(self.bytes);
        self.queue.not_full.notify_one();
    }
}

impl<T> BoundedByteQueue<T> {
    /// Create a queue capping retained raw bytes at `max_bytes` (minimum 1 byte).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1),
            state: Mutex::new(QueueState {
                items: VecDeque::new(),
                in_flight_bytes: 0,
                closed: false,
                aborted: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    /// Push `item` consuming `bytes` of queue budget, blocking while full.
    ///
    /// Returns `false` if the queue was aborted or closed while waiting.
    pub fn push(&self, item: T, bytes: usize) -> bool {
        let mut state = self.state.lock();
        while !state.aborted
            && !state.closed
            && state.in_flight_bytes > 0
            && state.in_flight_bytes.saturating_add(bytes) > self.max_bytes
        {
            self.not_full.wait(&mut state);
        }
        if state.aborted || state.closed {
            return false;
        }
        state.in_flight_bytes = state.in_flight_bytes.saturating_add(bytes);
        state.items.push_back((item, bytes));
        self.not_empty.notify_one();
        true
    }

    /// Pop the next prefetched item and its byte-reservation permit.
    ///
    /// Returns `None` once the queue is aborted or closed and drained.
    pub fn pop(&self) -> Option<(T, QueuePermit<'_, T>)> {
        let mut state = self.state.lock();
        while !state.aborted && state.items.is_empty() && !state.closed {
            self.not_empty.wait(&mut state);
        }
        if state.aborted {
            return None;
        }
        let (item, bytes) = state.items.pop_front()?;
        Some((item, QueuePermit { queue: self, bytes }))
    }

    /// Mark production finished and wake any waiting consumers to drain and exit.
    pub fn close(&self) {
        let mut state = self.state.lock();
        state.closed = true;
        self.not_empty.notify_all();
    }

    /// Abort the queue on error or panic, immediately waking all waiters.
    pub fn abort(&self) {
        let mut state = self.state.lock();
        state.aborted = true;
        state.items.clear();
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    /// Current bytes held in the queue or actively being decoded by consumers.
    pub fn in_flight_bytes(&self) -> usize {
        self.state.lock().in_flight_bytes
    }
}

struct AbortOnDrop<'a, T> {
    queue: &'a BoundedByteQueue<T>,
    armed: bool,
}

impl<T> Drop for AbortOnDrop<'_, T> {
    fn drop(&mut self) {
        if self.armed {
            self.queue.abort();
        }
    }
}

fn record_first_error<E: Send>(slot: &Mutex<Option<E>>, aborted: &AtomicBool, err: E) {
    aborted.store(true, Ordering::Release);
    let mut guard = slot.lock();
    if guard.is_none() {
        *guard = Some(err);
    }
}

/// Execute `task_count` indexed tasks through a bounded producer-consumer
/// pipeline with `io_concurrency` I/O producer threads and `compute_threads`
/// CPU consumer workers.
///
/// Tasks are claimed by producers in strict ascending index order `0..task_count`
/// (so callers pre-sorting by `(file_idx, physical_byte_offset)` achieve strictly
/// monotonic disk reads when `io_concurrency == 1`). `fetch_fn` returns
/// `Ok(Some((item, byte_len)))` to enqueue work for parallel decode, or
/// `Ok(None)` when the item was completed inline.
pub fn run_bounded_prefetch_pipeline<T, E, FFetch, FDecode>(
    task_count: usize,
    io_concurrency: usize,
    compute_threads: usize,
    max_prefetch_bytes: usize,
    fetch_fn: FFetch,
    decode_fn: FDecode,
) -> std::result::Result<(), E>
where
    T: Send,
    E: Send,
    FFetch: Fn(usize) -> std::result::Result<Option<(T, usize)>, E> + Sync,
    FDecode: Fn(T) -> std::result::Result<(), E> + Sync,
{
    if task_count == 0 {
        return Ok(());
    }
    let max_producers = compute_threads.saturating_sub(1).max(1);
    let producers = io_concurrency.clamp(1, max_producers).min(task_count);
    let consumers = compute_threads
        .saturating_sub(producers)
        .max(1)
        .min(task_count);
    let queue: BoundedByteQueue<T> = BoundedByteQueue::new(max_prefetch_bytes);
    let next_idx = AtomicUsize::new(0);
    let remaining_producers = AtomicUsize::new(producers);
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let q_ref = &queue;
    let err_ref = &first_err;
    let abort_ref = &aborted;
    let next_ref = &next_idx;
    let rem_ref = &remaining_producers;
    let fetch_ref = &fetch_fn;
    let decode_ref = &decode_fn;

    let run_consumer = || {
        let mut guard = AbortOnDrop {
            queue: q_ref,
            armed: true,
        };
        while !abort_ref.load(Ordering::Acquire) {
            let Some((item, permit)) = q_ref.pop() else {
                break;
            };
            if let Err(err) = decode_ref(item) {
                record_first_error(err_ref, abort_ref, err);
                q_ref.abort();
                drop(permit);
                guard.armed = false;
                return;
            }
            drop(permit);
        }
        guard.armed = false;
    };

    let run_producer = || {
        let mut guard = AbortOnDrop {
            queue: q_ref,
            armed: true,
        };
        loop {
            if abort_ref.load(Ordering::Acquire) {
                break;
            }
            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
            if idx >= task_count {
                break;
            }
            match fetch_ref(idx) {
                Ok(Some((item, bytes))) => {
                    if !q_ref.push(item, bytes) {
                        break;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    record_first_error(err_ref, abort_ref, err);
                    q_ref.abort();
                    guard.armed = false;
                    return;
                }
            }
        }
        guard.armed = false;
        if rem_ref.fetch_sub(1, Ordering::AcqRel) == 1 {
            q_ref.close();
        }
    };

    std::thread::scope(|scope| {
        for _ in 0..producers {
            scope.spawn(run_producer);
        }
        #[cfg(feature = "rayon")]
        {
            let active_threads = rayon::current_num_threads();
            if consumers > 1 && active_threads > 1 {
                let active_consumers = Arc::new(AtomicUsize::new(0));
                rayon::broadcast(|_| {
                    if active_consumers.fetch_add(1, Ordering::AcqRel) < consumers {
                        run_consumer();
                    }
                });
            } else {
                run_consumer();
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            if consumers > 1 {
                std::thread::scope(|c_scope| {
                    for _ in 0..consumers {
                        c_scope.spawn(run_consumer);
                    }
                });
            } else {
                run_consumer();
            }
        }
    });

    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn single_producer_enforces_serial_ordered_reads_and_byte_backpressure() {
        let task_count = 16usize;
        let item_bytes = 1024usize;
        let max_prefetch_bytes = 3 * item_bytes;

        let active_reads = AtomicUsize::new(0);
        let peak_reads = AtomicUsize::new(0);
        let active_bytes = AtomicUsize::new(0);
        let peak_bytes = AtomicUsize::new(0);
        let read_order = Mutex::new(Vec::with_capacity(task_count));
        let results = Mutex::new(vec![0usize; task_count]);

        let update_peak = |counter: &AtomicUsize, val: usize| {
            let mut cur = counter.load(Ordering::Relaxed);
            while val > cur {
                match counter.compare_exchange_weak(cur, val, Ordering::SeqCst, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        };

        run_bounded_prefetch_pipeline::<(usize, Vec<u8>), &'static str, _, _>(
            task_count,
            1,
            4,
            max_prefetch_bytes,
            |idx| {
                let now_reads = active_reads.fetch_add(1, Ordering::SeqCst) + 1;
                update_peak(&peak_reads, now_reads);
                read_order.lock().push(idx);
                let cur_bytes = active_bytes.fetch_add(item_bytes, Ordering::SeqCst) + item_bytes;
                update_peak(&peak_bytes, cur_bytes);
                // Hold the item briefly so concurrent producers would overlap if enabled.
                std::thread::sleep(Duration::from_millis(2));
                active_reads.fetch_sub(1, Ordering::SeqCst);
                Ok(Some(((idx, vec![idx as u8; item_bytes]), item_bytes)))
            },
            |(idx, buf)| {
                std::thread::sleep(Duration::from_millis(6));
                results.lock()[idx] = buf.iter().map(|&b| b as usize).sum();
                active_bytes.fetch_sub(item_bytes, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(peak_reads.load(Ordering::SeqCst), 1);
        assert_eq!(*read_order.lock(), (0..task_count).collect::<Vec<_>>());
        assert!(
            peak_bytes.load(Ordering::SeqCst) <= max_prefetch_bytes + item_bytes,
            "peak_bytes={} exceeded cap {} + single in-flight producer item",
            peak_bytes.load(Ordering::SeqCst),
            max_prefetch_bytes
        );
        for (idx, &sum) in results.lock().iter().enumerate() {
            assert_eq!(sum, idx * item_bytes);
        }
    }

    #[test]
    fn oversized_item_and_error_paths_do_not_deadlock() {
        // Item larger than max_prefetch_bytes still progresses once queue drains.
        let seen = Mutex::new(Vec::new());
        run_bounded_prefetch_pipeline::<usize, &'static str, _, _>(
            4,
            1,
            2,
            16,
            |idx| Ok(Some((idx, 1024))),
            |idx| {
                seen.lock().push(idx);
                Ok(())
            },
        )
        .unwrap();
        let mut out = seen.into_inner();
        out.sort_unstable();
        assert_eq!(out, vec![0, 1, 2, 3]);

        // Producer error aborts cleanly.
        let prod_err = run_bounded_prefetch_pipeline::<usize, &'static str, _, _>(
            8,
            1,
            4,
            64,
            |idx| {
                if idx == 2 {
                    Err("producer failed")
                } else {
                    Ok(Some((idx, 16)))
                }
            },
            |_idx| Ok(()),
        );
        assert_eq!(prod_err, Err("producer failed"));

        // Consumer error aborts producer waiting on backpressure.
        let cons_err = run_bounded_prefetch_pipeline::<usize, &'static str, _, _>(
            16,
            1,
            2,
            16,
            |idx| Ok(Some((idx, 16))),
            |idx| {
                if idx == 1 {
                    Err("consumer failed")
                } else {
                    std::thread::sleep(Duration::from_millis(5));
                    Ok(())
                }
            },
        );
        assert_eq!(cons_err, Err("consumer failed"));
    }

    #[test]
    fn total_active_threads_respect_compute_thread_budget() {
        for (io_conc, compute_budget) in [(1usize, 4usize), (2usize, 4usize), (4usize, 2usize)] {
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let update_peak = |val: usize| {
                let mut cur = peak.load(Ordering::Relaxed);
                while val > cur {
                    match peak.compare_exchange_weak(cur, val, Ordering::SeqCst, Ordering::Relaxed)
                    {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
            };
            run_bounded_prefetch_pipeline::<usize, &'static str, _, _>(
                24,
                io_conc,
                compute_budget,
                16 * 1024,
                |idx| {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    update_peak(cur);
                    std::thread::sleep(Duration::from_millis(5));
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(Some((idx, 64)))
                },
                |_idx| {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    update_peak(cur);
                    std::thread::sleep(Duration::from_millis(5));
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .unwrap();
            assert!(
                peak.load(Ordering::SeqCst) <= compute_budget,
                "io_conc={io_conc} compute_budget={compute_budget}: peak_total_threads={}",
                peak.load(Ordering::SeqCst)
            );
        }
    }
}
