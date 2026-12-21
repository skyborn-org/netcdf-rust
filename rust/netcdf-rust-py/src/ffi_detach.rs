//! Centralized GIL-release helpers enforcing scoped Rayon thread budgets.

use std::mem::{ManuallyDrop, MaybeUninit};

use pyo3::Python;

#[inline(never)]
#[expect(
    clippy::disallowed_methods,
    reason = "centralized GIL-release helper enforcing scoped Rayon thread budgets"
)]
fn detach_scoped_dyn(
    py: Python<'_>,
    explicit_threads: Option<usize>,
    f: &mut (dyn FnMut() + Send),
) {
    py.detach(move || netcdf_planner::run_with_threads(explicit_threads, f));
}

#[inline(never)]
#[expect(
    clippy::disallowed_methods,
    reason = "centralized GIL-release helper for strictly serial operations"
)]
fn detach_serial_dyn(py: Python<'_>, f: &mut (dyn FnMut() + Send)) {
    py.detach(f);
}

fn run_once_dyn<T: Send>(
    f: impl FnOnce() -> T + Send,
    runner: impl FnOnce(&mut (dyn FnMut() + Send)),
) -> T {
    let mut func = ManuallyDrop::new(f);
    let mut out = MaybeUninit::<T>::uninit();
    let mut wrapper = || {
        // SAFETY: `runner` invokes `wrapper` strictly once on every path.
        let cb = unsafe { ManuallyDrop::take(&mut func) };
        out.write(cb());
    };
    runner(&mut wrapper);
    // SAFETY: `wrapper` initializes `out` before `runner` returns normally.
    unsafe { out.assume_init() }
}

/// Release the GIL and execute `f` inside `netcdf_planner::run_with_threads`.
///
/// Use for any operation that can invoke Rayon (reads, writes, ops, concat,
/// rechunk, compare, batch/multi-file, CDL, NCZarr, archive).
pub(crate) fn detach_scoped<T: Send>(
    py: Python<'_>,
    explicit_threads: Option<usize>,
    f: impl FnOnce() -> T + Send,
) -> T {
    run_once_dyn(f, |cb| detach_scoped_dyn(py, explicit_threads, cb))
}

/// Release the GIL for strictly serial I/O, metadata-only, or open/close work
/// that cannot invoke Rayon.
pub(crate) fn detach_serial<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
    run_once_dyn(f, |cb| detach_serial_dyn(py, cb))
}
