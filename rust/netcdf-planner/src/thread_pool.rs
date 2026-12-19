//! Bounded, cached scoped Rayon thread-pool controller.
//!
//! Allows callers to bound parallelism dynamically per calling OS thread (via
//! [`set_scoped_threads`] or [`run_with_threads`]) without mutating the
//! process-wide global Rayon pool or creating new OS threads on every call.

use std::cell::Cell;
use std::collections::VecDeque;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::{Arc, Mutex, OnceLock};

/// Maximum number of scoped Rayon thread pools retained in the LRU cache.
pub const DEFAULT_POOL_CACHE_CAPACITY: usize = 8;

type PoolCacheEntry = (usize, Arc<rayon::ThreadPool>);
type PidPoolCache = (u32, VecDeque<PoolCacheEntry>);

static INITIAL_PID: OnceLock<u32> = OnceLock::new();
static POOL_CACHE: OnceLock<Mutex<PidPoolCache>> = OnceLock::new();

thread_local! {
    static SCOPED_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
    static LIVE_POOL: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
}

#[inline]
fn initial_pid() -> u32 {
    *INITIAL_PID.get_or_init(std::process::id)
}

#[inline]
fn default_post_fork_threads() -> usize {
    if let Ok(raw) = std::env::var("RAYON_NUM_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1)
}

#[inline]
fn live_pool_for_pid(pid: u32) -> Option<usize> {
    LIVE_POOL.with(|cell| match cell.get() {
        Some((live_pid, n)) if live_pid == pid => Some(n),
        _ => None,
    })
}

struct ScopedThreadsGuard {
    prev: Option<usize>,
}

impl ScopedThreadsGuard {
    #[inline]
    fn enter(n: Option<usize>) -> Self {
        Self {
            prev: set_scoped_threads(n),
        }
    }
}

impl Drop for ScopedThreadsGuard {
    #[inline]
    fn drop(&mut self) {
        set_scoped_threads(self.prev);
    }
}

struct LivePoolGuard {
    prev: Option<(u32, usize)>,
}

impl LivePoolGuard {
    #[inline]
    fn enter(pid: u32, threads: usize) -> Self {
        Self {
            prev: LIVE_POOL.with(|cell| cell.replace(Some((pid, threads)))),
        }
    }
}

impl Drop for LivePoolGuard {
    #[inline]
    fn drop(&mut self) {
        LIVE_POOL.with(|cell| cell.set(self.prev));
    }
}

#[inline]
fn evict_stale_pid_pools(guard: &mut PidPoolCache, pid: u32) {
    if guard.0 != pid {
        // Pre-fork Rayon pools own threads that no longer exist in a forked child;
        // dropping them would deadlock waiting to join vanished OS threads.
        let stale = std::mem::take(&mut guard.1);
        std::mem::forget(stale);
        guard.0 = pid;
    }
}

fn pool_cache() -> &'static Mutex<PidPoolCache> {
    let _ = initial_pid();
    POOL_CACHE.get_or_init(|| {
        Mutex::new((
            std::process::id(),
            VecDeque::with_capacity(DEFAULT_POOL_CACHE_CAPACITY),
        ))
    })
}

/// Number of scoped Rayon thread pools currently cached for this process.
pub fn cached_pool_count() -> usize {
    let Some(cache) = POOL_CACHE.get() else {
        return 0;
    };
    let pid = std::process::id();
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    evict_stale_pid_pools(&mut guard, pid);
    guard.1.len()
}

/// Clear all cached scoped Rayon thread pools for the current process.
pub fn clear_pool_cache() {
    if let Some(cache) = POOL_CACHE.get() {
        let pid = std::process::id();
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        guard.1.clear();
    }
}

fn lookup_cached_pool(
    guard: &mut PidPoolCache,
    num_threads: usize,
) -> Option<Arc<rayon::ThreadPool>> {
    let pos = guard.1.iter().position(|(n, _)| *n == num_threads)?;
    let entry = guard.1.remove(pos)?;
    let pool = Arc::clone(&entry.1);
    guard.1.push_back(entry);
    Some(pool)
}

fn get_or_build_pool(
    num_threads: usize,
) -> std::result::Result<Arc<rayon::ThreadPool>, rayon::ThreadPoolBuildError> {
    let pid = std::process::id();
    let cache = pool_cache();
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        if let Some(pool) = lookup_cached_pool(&mut guard, num_threads) {
            return Ok(pool);
        }
    }

    // Build outside the mutex so distinct sizes initialize concurrently.
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?,
    );

    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    evict_stale_pid_pools(&mut guard, pid);
    if let Some(existing) = lookup_cached_pool(&mut guard, num_threads) {
        return Ok(existing);
    }
    while guard.1.len() >= DEFAULT_POOL_CACHE_CAPACITY {
        guard.1.pop_front();
    }
    guard.1.push_back((num_threads, Arc::clone(&pool)));
    Ok(pool)
}

/// Set or clear the calling OS thread's scoped Rayon thread count override.
///
/// Returns the previous override. `Some(0)` is clamped to `Some(1)`.
#[inline]
pub fn set_scoped_threads(n: Option<usize>) -> Option<usize> {
    SCOPED_THREADS.with(|cell| cell.replace(n.map(|v| v.max(1))))
}

/// Return the calling OS thread's active scoped Rayon thread override, if any.
#[inline]
pub fn current_scoped_threads() -> Option<usize> {
    SCOPED_THREADS.with(Cell::get)
}

/// Return the effective Rayon thread count on the calling thread without
/// touching a dead pre-fork global Rayon pool.
#[inline]
pub fn active_rayon_threads() -> usize {
    if let Some(n) = current_scoped_threads() {
        return n.max(1);
    }
    let pid = std::process::id();
    if let Some(n) = live_pool_for_pid(pid) {
        return n;
    }
    if rayon::current_thread_index().is_some() {
        return rayon::current_num_threads();
    }
    if pid != initial_pid() {
        return default_post_fork_threads();
    }
    rayon::current_num_threads()
}

/// Return `true` when `work_items >= min_items` and effective parallelism exceeds `1`.
#[inline]
pub fn should_parallelize(work_items: usize, min_items: usize) -> bool {
    if work_items < min_items || current_scoped_threads() == Some(1) {
        return false;
    }
    active_rayon_threads() > 1
}

#[inline(never)]
fn run_in_pool_or_inline(pid: u32, threads: usize, f: &mut (dyn FnMut() + Send)) {
    if threads <= 1 {
        let _scoped = ScopedThreadsGuard::enter(Some(1));
        f();
        return;
    }
    match get_or_build_pool(threads) {
        Ok(pool) => pool.install(|| {
            let _scoped = ScopedThreadsGuard::enter(Some(threads));
            let _live = LivePoolGuard::enter(pid, threads);
            f();
        }),
        Err(_) => {
            let _scoped = ScopedThreadsGuard::enter(Some(1));
            f();
        }
    }
}

#[inline(never)]
fn run_with_resolved_dyn(target: Option<usize>, f: &mut (dyn FnMut() + Send)) {
    let pid = std::process::id();
    let init_pid = initial_pid();
    let Some(n) = target else {
        if pid == init_pid
            || live_pool_for_pid(pid).is_some()
            || rayon::current_thread_index().is_some()
        {
            f();
            return;
        }
        run_in_pool_or_inline(pid, default_post_fork_threads(), f);
        return;
    };

    let eff = n.max(1);
    if eff == 1 {
        let _scoped = ScopedThreadsGuard::enter(Some(1));
        f();
        return;
    }
    if live_pool_for_pid(pid) == Some(eff)
        || (pid == init_pid
            && live_pool_for_pid(pid).is_none()
            && eff == rayon::current_num_threads())
    {
        let _scoped = ScopedThreadsGuard::enter(Some(eff));
        f();
        return;
    }
    run_in_pool_or_inline(pid, eff, f);
}

/// Execute `f` with an already-resolved optional scoped thread count `target`,
/// avoiding heap boxing via [`ManuallyDrop`] + [`MaybeUninit`].
#[inline]
pub fn run_with_resolved<R: Send>(target: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    let mut func = ManuallyDrop::new(f);
    let mut out = MaybeUninit::<R>::uninit();
    let mut wrapper = || {
        // SAFETY: `run_with_resolved_dyn` invokes `wrapper` strictly once on every path.
        let cb = unsafe { ManuallyDrop::take(&mut func) };
        out.write(cb());
    };
    run_with_resolved_dyn(target, &mut wrapper);
    // SAFETY: `wrapper` initializes `out` before `run_with_resolved_dyn` returns normally.
    unsafe { out.assume_init() }
}

/// Execute `f` inside `n` scoped Rayon threads (falling back to
/// [`current_scoped_threads`] when `n` is `None`).
#[inline]
pub fn run_with_threads<R: Send>(n: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    run_with_resolved(n.or_else(current_scoped_threads), f)
}
