//! Linux-only optional `io_uring` SQE-batched asynchronous chunk prefetch
//! backend strictly gated on [`StorageMedium::SolidState`].
//!
//! When running on [`StorageMedium::Rotational`], [`StorageMedium::TapeOrOffline`],
//! [`StorageMedium::Unknown`], non-Linux operating systems, older kernels
//! (`ENOSYS`), container seccomp filters (`EPERM`/`EACCES`), or resource-constrained
//! environments (`ENOMEM`), requests automatically stay on or fall back to the
//! guarded synchronous positioned-read path (`pread`/`preadv`) without disrupting
//! decoupled sequential HDD/tape protection.

use std::fs::File;
use std::io;
#[cfg(any(target_os = "linux", all(unix, test)))]
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
#[cfg(any(target_os = "linux", all(unix, test)))]
use std::sync::Mutex;

use crate::fs_detect::StorageMedium;
use crate::reader::PositionalReader;
#[cfg(any(target_os = "linux", all(unix, test)))]
use crate::retry::{
    eof_with_snapshot_check, is_eagain_error, is_eintr_error, is_estale_error, reopen_with_retry,
};
use crate::retry::{
    read_ranges_preadv_with_policy, IoRetryPolicy, MAX_EINTR_RETRIES, MAX_PREAD_LEN,
};
#[cfg(any(target_os = "linux", all(unix, test)))]
use crate::snapshot::check_snapshot;
use crate::snapshot::FileSnapshot;
use crate::{GuardError, Result};

/// Default `io_uring` submission queue depth (entries).
pub const DEFAULT_IO_URING_QUEUE_DEPTH: u32 = 64;

/// Default maximum SQEs queued per `io_uring_enter` submission batch.
pub const DEFAULT_IO_URING_MAX_BATCH_SIZE: usize = 32;

/// Default maximum byte span per individual `io_uring` read SQE (8 MiB).
pub const DEFAULT_IO_URING_MAX_SQE_BYTES: usize = 8 * 1024 * 1024;

/// Default minimum number of non-empty ranges required to dispatch `io_uring`.
pub const DEFAULT_IO_URING_MIN_BATCH_RANGES: usize = 1;

/// Default consecutive `EINTR` retry ceiling for `io_uring` enter and CQE loops.
pub const DEFAULT_IO_URING_MAX_EINTR_RETRIES: usize = MAX_EINTR_RETRIES;

/// Linux kernel `MAX_RW_COUNT` upper bound for a single read SQE (`0x7fff_f000`).
pub const MAX_IO_URING_SQE_BYTES: usize = MAX_PREAD_LEN;

/// Fallback policy applied when `io_uring` is unavailable on [`StorageMedium::SolidState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoUringFallbackPolicy {
    /// Transparently fall back to guarded synchronous positioned reads
    /// (`pread`/`preadv`) and record the fallback reason in telemetry.
    #[default]
    PositionedRead,
    /// Return an error instead of falling back when `io_uring` is enabled on
    /// [`StorageMedium::SolidState`] but rejected or unsupported at runtime.
    FailIfUnavailable,
}

/// Reason why a read stayed on or fell back to synchronous positioned reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoUringFallbackReason {
    /// Disabled explicitly via [`IoUringPrefetchConfig::enabled`].
    DisabledByConfig,
    /// Current target OS is not Linux.
    UnsupportedOs,
    /// Target medium is not [`StorageMedium::SolidState`].
    NonSolidStateMedium(StorageMedium),
    /// Non-empty range count fell below [`IoUringPrefetchConfig::min_batch_ranges`].
    BelowBatchThreshold,
    /// Kernel does not implement `io_uring` syscalls (`ENOSYS`).
    SyscallUnsupported,
    /// Kernel, seccomp, or `sysctl` denied `io_uring` (`EPERM`/`EACCES`).
    PermissionDenied,
    /// Insufficient memory or descriptor quota (`ENOMEM`/`EMFILE`/`ENFILE`/`EAGAIN`).
    ResourceLimit,
    /// Invalid or unsupported setup/mmap parameter (`EINVAL`/other setup errno).
    InvalidSetup,
    /// Runtime submission or CQE execution failed in a way requiring fallback.
    RuntimeError,
}

impl IoUringFallbackReason {
    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DisabledByConfig => "disabled_by_config",
            Self::UnsupportedOs => "unsupported_os",
            Self::NonSolidStateMedium(StorageMedium::Rotational) => "non_ssd_rotational",
            Self::NonSolidStateMedium(StorageMedium::TapeOrOffline) => "non_ssd_tape_or_offline",
            Self::NonSolidStateMedium(StorageMedium::Unknown) => "non_ssd_unknown",
            Self::NonSolidStateMedium(StorageMedium::SolidState) => "non_ssd_unexpected",
            Self::BelowBatchThreshold => "below_batch_threshold",
            Self::SyscallUnsupported => "syscall_unsupported",
            Self::PermissionDenied => "permission_denied",
            Self::ResourceLimit => "resource_limit",
            Self::InvalidSetup => "invalid_setup",
            Self::RuntimeError => "runtime_error",
        }
    }

    fn encode_u8(self) -> u8 {
        match self {
            Self::DisabledByConfig => 1,
            Self::UnsupportedOs => 2,
            Self::NonSolidStateMedium(StorageMedium::Rotational) => 3,
            Self::NonSolidStateMedium(StorageMedium::TapeOrOffline) => 4,
            Self::NonSolidStateMedium(StorageMedium::Unknown) => 5,
            Self::NonSolidStateMedium(StorageMedium::SolidState) => 6,
            Self::BelowBatchThreshold => 7,
            Self::SyscallUnsupported => 8,
            Self::PermissionDenied => 9,
            Self::ResourceLimit => 10,
            Self::InvalidSetup => 11,
            Self::RuntimeError => 12,
        }
    }

    fn decode_u8(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::DisabledByConfig),
            2 => Some(Self::UnsupportedOs),
            3 => Some(Self::NonSolidStateMedium(StorageMedium::Rotational)),
            4 => Some(Self::NonSolidStateMedium(StorageMedium::TapeOrOffline)),
            5 => Some(Self::NonSolidStateMedium(StorageMedium::Unknown)),
            6 => Some(Self::NonSolidStateMedium(StorageMedium::SolidState)),
            7 => Some(Self::BelowBatchThreshold),
            8 => Some(Self::SyscallUnsupported),
            9 => Some(Self::PermissionDenied),
            10 => Some(Self::ResourceLimit),
            11 => Some(Self::InvalidSetup),
            12 => Some(Self::RuntimeError),
            _ => None,
        }
    }
}

/// Typed configuration for [`IoUringPrefetcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoUringPrefetchConfig {
    /// Master enable switch (`false` keeps all reads on positioned I/O).
    pub enabled: bool,
    /// Submission queue ring capacity (must be a non-zero power of two).
    pub queue_depth: u32,
    /// Maximum number of SQEs pushed per `io_uring_enter` submission cycle.
    pub max_batch_size: usize,
    /// Maximum payload size in bytes for a single SQE; larger ranges are split.
    pub max_sqe_bytes: usize,
    /// Minimum non-empty range count required to dispatch through `io_uring`.
    pub min_batch_ranges: usize,
    /// Minimum ceiling on consecutive `EINTR` retries for `io_uring` syscalls/CQEs.
    pub max_eintr_retries: usize,
    /// Runtime fallback policy when `io_uring` is unavailable on solid-state media.
    pub fallback_policy: IoUringFallbackPolicy,
}

impl Default for IoUringPrefetchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            queue_depth: DEFAULT_IO_URING_QUEUE_DEPTH,
            max_batch_size: DEFAULT_IO_URING_MAX_BATCH_SIZE,
            max_sqe_bytes: DEFAULT_IO_URING_MAX_SQE_BYTES,
            min_batch_ranges: DEFAULT_IO_URING_MIN_BATCH_RANGES,
            max_eintr_retries: DEFAULT_IO_URING_MAX_EINTR_RETRIES,
            fallback_policy: IoUringFallbackPolicy::PositionedRead,
        }
    }
}

impl IoUringPrefetchConfig {
    /// Return a configuration with `io_uring` explicitly disabled.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Validate all fields so downstream execution never relies on silent clamping.
    pub fn validate(&self) -> Result<()> {
        if self.queue_depth == 0 || !self.queue_depth.is_power_of_two() {
            return Err(GuardError::InvalidPolicy(format!(
                "io_uring queue_depth ({}) must be a non-zero power of two",
                self.queue_depth
            )));
        }
        if self.max_batch_size == 0 {
            return Err(GuardError::InvalidPolicy(
                "io_uring max_batch_size must be positive".to_string(),
            ));
        }
        if self.max_sqe_bytes == 0 || self.max_sqe_bytes > MAX_IO_URING_SQE_BYTES {
            return Err(GuardError::InvalidPolicy(format!(
                "io_uring max_sqe_bytes ({}) must be in 1..={MAX_IO_URING_SQE_BYTES}",
                self.max_sqe_bytes
            )));
        }
        if self.min_batch_ranges == 0 {
            return Err(GuardError::InvalidPolicy(
                "io_uring min_batch_ranges must be positive".to_string(),
            ));
        }
        if self.max_eintr_retries == 0 {
            return Err(GuardError::InvalidPolicy(
                "io_uring max_eintr_retries must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// Dispatch backend actually used for a single [`IoUringPrefetcher`] read call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoUringDispatchMode {
    /// Executed via Linux `io_uring` SQE batching.
    IoUring,
    /// Executed via guarded synchronous positioned reads (`pread`/`preadv`).
    PositionedReadFallback(IoUringFallbackReason),
}

/// Per-call execution report returned by [`IoUringPrefetcher`] read methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoUringReadOutcome {
    /// Backend used for this call.
    pub mode: IoUringDispatchMode,
    /// Number of SQEs submitted via `io_uring` (0 when on positioned fallback).
    pub sqes_submitted: usize,
    /// Number of CQEs reaped via `io_uring` (0 when on positioned fallback).
    pub cqes_completed: usize,
    /// Total bytes transferred into destination buffers.
    pub bytes_read: usize,
}

/// Cumulative lock-free telemetry snapshot for an [`IoUringPrefetcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoUringTelemetrySnapshot {
    /// Calls fulfilled through the `io_uring` SQE-batched backend.
    pub io_uring_dispatches: u64,
    /// Calls fulfilled through the positioned-read fallback path.
    pub positioned_fallbacks: u64,
    /// Total SQEs submitted over the prefetcher's lifetime.
    pub sqes_submitted: u64,
    /// Total CQEs completed over the prefetcher's lifetime.
    pub cqes_completed: u64,
    /// Total payload bytes read across both paths.
    pub bytes_read: u64,
    /// Whether an active `io_uring` ring is currently held.
    pub ring_available: bool,
    /// Initial reason `io_uring` was bypassed or unavailable, if any.
    pub initial_fallback_reason: Option<IoUringFallbackReason>,
    /// Most recent fallback reason observed during a read call, if any.
    pub last_fallback_reason: Option<IoUringFallbackReason>,
}

struct TelemetryState {
    io_uring_dispatches: AtomicU64,
    positioned_fallbacks: AtomicU64,
    sqes_submitted: AtomicU64,
    cqes_completed: AtomicU64,
    bytes_read: AtomicU64,
    ring_available: AtomicBool,
    initial_fallback_code: AtomicU8,
    last_fallback_code: AtomicU8,
}

impl TelemetryState {
    fn new(ring_available: bool, initial_fallback: Option<IoUringFallbackReason>) -> Self {
        let code = initial_fallback.map_or(0, IoUringFallbackReason::encode_u8);
        Self {
            io_uring_dispatches: AtomicU64::new(0),
            positioned_fallbacks: AtomicU64::new(0),
            sqes_submitted: AtomicU64::new(0),
            cqes_completed: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            ring_available: AtomicBool::new(ring_available),
            initial_fallback_code: AtomicU8::new(code),
            last_fallback_code: AtomicU8::new(code),
        }
    }

    #[cfg(any(target_os = "linux", all(unix, test)))]
    fn record_io_uring(&self, sqes: usize, cqes: usize, bytes: usize) {
        self.io_uring_dispatches.fetch_add(1, Ordering::Relaxed);
        self.sqes_submitted
            .fetch_add(u64::try_from(sqes).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.cqes_completed
            .fetch_add(u64::try_from(cqes).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.bytes_read
            .fetch_add(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }

    fn record_fallback(&self, reason: IoUringFallbackReason, bytes: usize) {
        self.positioned_fallbacks.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.last_fallback_code
            .store(reason.encode_u8(), Ordering::Relaxed);
    }

    #[cfg(any(target_os = "linux", all(unix, test)))]
    fn mark_ring_disabled(&self, reason: IoUringFallbackReason) {
        self.ring_available.store(false, Ordering::Release);
        self.last_fallback_code
            .store(reason.encode_u8(), Ordering::Relaxed);
    }

    fn snapshot(&self) -> IoUringTelemetrySnapshot {
        IoUringTelemetrySnapshot {
            io_uring_dispatches: self.io_uring_dispatches.load(Ordering::Relaxed),
            positioned_fallbacks: self.positioned_fallbacks.load(Ordering::Relaxed),
            sqes_submitted: self.sqes_submitted.load(Ordering::Relaxed),
            cqes_completed: self.cqes_completed.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            ring_available: self.ring_available.load(Ordering::Acquire),
            initial_fallback_reason: IoUringFallbackReason::decode_u8(
                self.initial_fallback_code.load(Ordering::Relaxed),
            ),
            last_fallback_reason: IoUringFallbackReason::decode_u8(
                self.last_fallback_code.load(Ordering::Relaxed),
            ),
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
const IORING_OP_READV: u8 = 1;
#[cfg(any(target_os = "linux", all(unix, test)))]
const IORING_ENTER_GETEVENTS: u32 = 1;
#[cfg(target_os = "linux")]
const IORING_FEAT_SINGLE_MMAP: u32 = 1;
#[cfg(target_os = "linux")]
const IORING_OFF_SQ_RING: libc::off_t = 0;
#[cfg(target_os = "linux")]
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
#[cfg(target_os = "linux")]
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    resv2: u64,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[cfg(target_os = "linux")]
const _: () = {
    assert!(std::mem::size_of::<IoUringParams>() == 120);
    assert!(std::mem::size_of::<IoUringSqe>() == 64);
    assert!(std::mem::size_of::<IoUringCqe>() == 16);
};

#[cfg(target_os = "linux")]
struct MappedRegion {
    ptr: *mut libc::c_void,
    len: usize,
}

#[cfg(target_os = "linux")]
impl MappedRegion {
    fn map(fd: i32, len: usize, offset: libc::off_t) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "zero-length io_uring mmap region",
            ));
        }
        // SAFETY: `fd` is a valid `io_uring` descriptor owned by the caller for
        // the duration of setup, `len > 0`, and `offset` is one of the kernel's
        // `IORING_OFF_*` page-aligned constants.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd,
                offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            Err(io::Error::last_os_error())
        } else {
            Ok(Self { ptr, len })
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for MappedRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != libc::MAP_FAILED && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` were returned by `libc::mmap` in `MappedRegion::map`.
            unsafe {
                let _ = libc::munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
trait RingStorage: Send {
    fn sq_head_ptr(&self) -> *mut u32;
    fn sq_tail_ptr(&self) -> *mut u32;
    fn sq_mask(&self) -> u32;
    fn sq_entries(&self) -> u32;
    fn sq_array_ptr(&self) -> *mut u32;
    fn sqes_ptr(&self) -> *mut IoUringSqe;
    fn cq_head_ptr(&self) -> *mut u32;
    fn cq_tail_ptr(&self) -> *mut u32;
    fn cq_mask(&self) -> u32;
    fn cq_entries(&self) -> u32;
    fn cq_cqes_ptr(&self) -> *mut IoUringCqe;
    fn enter(&mut self, to_submit: u32, min_complete: u32, flags: u32) -> io::Result<u32>;
}

#[cfg(target_os = "linux")]
struct LinuxRingStorage {
    fd: std::os::fd::OwnedFd,
    _sq_map: MappedRegion,
    _cq_map: Option<MappedRegion>,
    _sqes_map: MappedRegion,
    sq_head: *mut u32,
    sq_tail: *mut u32,
    sq_mask: u32,
    sq_entries: u32,
    sq_array: *mut u32,
    sqes: *mut IoUringSqe,
    cq_head: *mut u32,
    cq_tail: *mut u32,
    cq_mask: u32,
    cq_entries: u32,
    cq_cqes: *mut IoUringCqe,
}

// SAFETY: `LinuxRingStorage` exclusively owns its `OwnedFd` and `mmap` regions and is
// only ever accessed under the `Mutex` inside `IoUringPrefetcher`.
#[cfg(target_os = "linux")]
unsafe impl Send for LinuxRingStorage {}

#[cfg(target_os = "linux")]
fn checked_ring_ptr<T>(
    base: *mut u8,
    mapped_len: usize,
    offset: u32,
    count: usize,
) -> io::Result<*mut T> {
    let off = usize::try_from(offset)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ring offset overflow"))?;
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ring size overflow"))?;
    let end = off
        .checked_add(bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ring end overflow"))?;
    if end > mapped_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "io_uring kernel offset exceeds mapped region",
        ));
    }
    // SAFETY: `off..off+bytes` was verified to lie within `[0, mapped_len]` of `base`.
    let ptr = unsafe { base.add(off) }.cast::<T>();
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "io_uring ring field is misaligned",
        ));
    }
    Ok(ptr)
}

#[cfg(target_os = "linux")]
impl LinuxRingStorage {
    fn setup(entries: u32) -> io::Result<Self> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        let mut params = IoUringParams::default();
        // SAFETY: `params` is zeroed/initialized `IoUringParams` passed to Linux `io_uring_setup`.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_io_uring_setup,
                libc::c_uint::from(entries),
                std::ptr::from_mut(&mut params),
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        let raw_fd = libc::c_int::try_from(rc)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "io_uring fd overflow"))?;
        // SAFETY: `io_uring_setup` returned a fresh file descriptor `raw_fd >= 0`.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let sq_entries_usize = usize::try_from(params.sq_entries)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sq_entries overflow"))?;
        let cq_entries_usize = usize::try_from(params.cq_entries)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "cq_entries overflow"))?;
        if sq_entries_usize == 0 || cq_entries_usize == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "kernel returned zero-sized io_uring ring",
            ));
        }

        let sq_ring_sz = usize::try_from(params.sq_off.array)
            .ok()
            .and_then(|off| {
                sq_entries_usize
                    .checked_mul(std::mem::size_of::<u32>())
                    .and_then(|sz| off.checked_add(sz))
            })
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "sq ring size overflow"))?;
        let cq_ring_sz = usize::try_from(params.cq_off.cqes)
            .ok()
            .and_then(|off| {
                cq_entries_usize
                    .checked_mul(std::mem::size_of::<IoUringCqe>())
                    .and_then(|sz| off.checked_add(sz))
            })
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "cq ring size overflow"))?;

        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        let sq_map_len = if single_mmap {
            sq_ring_sz.max(cq_ring_sz)
        } else {
            sq_ring_sz
        };
        let sq_map = MappedRegion::map(fd.as_raw_fd(), sq_map_len, IORING_OFF_SQ_RING)?;
        let cq_map = if single_mmap {
            None
        } else {
            Some(MappedRegion::map(
                fd.as_raw_fd(),
                cq_ring_sz,
                IORING_OFF_CQ_RING,
            )?)
        };
        let sqes_sz = sq_entries_usize
            .checked_mul(std::mem::size_of::<IoUringSqe>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "sqes size overflow"))?;
        let sqes_map = MappedRegion::map(fd.as_raw_fd(), sqes_sz, IORING_OFF_SQES)?;

        let sq_base = sq_map.ptr.cast::<u8>();
        let (cq_base, cq_map_len) = match &cq_map {
            Some(m) => (m.ptr.cast::<u8>(), m.len),
            None => (sq_base, sq_map.len),
        };

        let sq_head = checked_ring_ptr::<u32>(sq_base, sq_map.len, params.sq_off.head, 1)?;
        let sq_tail = checked_ring_ptr::<u32>(sq_base, sq_map.len, params.sq_off.tail, 1)?;
        let sq_mask_ptr = checked_ring_ptr::<u32>(sq_base, sq_map.len, params.sq_off.ring_mask, 1)?;
        let sq_entries_ptr =
            checked_ring_ptr::<u32>(sq_base, sq_map.len, params.sq_off.ring_entries, 1)?;
        let sq_array =
            checked_ring_ptr::<u32>(sq_base, sq_map.len, params.sq_off.array, sq_entries_usize)?;

        let cq_head = checked_ring_ptr::<u32>(cq_base, cq_map_len, params.cq_off.head, 1)?;
        let cq_tail = checked_ring_ptr::<u32>(cq_base, cq_map_len, params.cq_off.tail, 1)?;
        let cq_mask_ptr = checked_ring_ptr::<u32>(cq_base, cq_map_len, params.cq_off.ring_mask, 1)?;
        let cq_entries_ptr =
            checked_ring_ptr::<u32>(cq_base, cq_map_len, params.cq_off.ring_entries, 1)?;
        let cq_cqes = checked_ring_ptr::<IoUringCqe>(
            cq_base,
            cq_map_len,
            params.cq_off.cqes,
            cq_entries_usize,
        )?;
        let sqes = checked_ring_ptr::<IoUringSqe>(
            sqes_map.ptr.cast::<u8>(),
            sqes_map.len,
            0,
            sq_entries_usize,
        )?;

        // SAFETY: `sq_mask_ptr`, `sq_entries_ptr`, `cq_mask_ptr`, and `cq_entries_ptr`
        // were bounds- and alignment-checked inside the mapped ring buffers.
        let (sq_mask, sq_entries, cq_mask, cq_entries) =
            unsafe { (*sq_mask_ptr, *sq_entries_ptr, *cq_mask_ptr, *cq_entries_ptr) };
        if sq_entries == 0 || cq_entries == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "kernel ring_entries reported zero",
            ));
        }

        Ok(Self {
            fd,
            _sq_map: sq_map,
            _cq_map: cq_map,
            _sqes_map: sqes_map,
            sq_head,
            sq_tail,
            sq_mask,
            sq_entries,
            sq_array,
            sqes,
            cq_head,
            cq_tail,
            cq_mask,
            cq_entries,
            cq_cqes,
        })
    }
}

#[cfg(target_os = "linux")]
impl RingStorage for LinuxRingStorage {
    fn sq_head_ptr(&self) -> *mut u32 {
        self.sq_head
    }
    fn sq_tail_ptr(&self) -> *mut u32 {
        self.sq_tail
    }
    fn sq_mask(&self) -> u32 {
        self.sq_mask
    }
    fn sq_entries(&self) -> u32 {
        self.sq_entries
    }
    fn sq_array_ptr(&self) -> *mut u32 {
        self.sq_array
    }
    fn sqes_ptr(&self) -> *mut IoUringSqe {
        self.sqes
    }
    fn cq_head_ptr(&self) -> *mut u32 {
        self.cq_head
    }
    fn cq_tail_ptr(&self) -> *mut u32 {
        self.cq_tail
    }
    fn cq_mask(&self) -> u32 {
        self.cq_mask
    }
    fn cq_entries(&self) -> u32 {
        self.cq_entries
    }
    fn cq_cqes_ptr(&self) -> *mut IoUringCqe {
        self.cq_cqes
    }
    fn enter(&mut self, to_submit: u32, min_complete: u32, flags: u32) -> io::Result<u32> {
        use std::os::fd::AsRawFd;

        let fd = libc::c_uint::try_from(self.fd.as_raw_fd())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "negative io_uring fd"))?;
        let argsz: libc::size_t = 0;
        // SAFETY: `self.fd` owns a live `io_uring` descriptor and all 6 arguments of
        // Linux `SYSCALL_DEFINE6(io_uring_enter, fd, to_submit, min_complete, flags, argp, argsz)`
        // are explicitly initialized (`argp = NULL`, `argsz = 0`).
        let rc = unsafe {
            libc::syscall(
                libc::SYS_io_uring_enter,
                fd,
                libc::c_uint::from(to_submit),
                libc::c_uint::from(min_complete),
                libc::c_uint::from(flags),
                std::ptr::null::<libc::c_void>(),
                argsz,
            )
        };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            u32::try_from(rc).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "io_uring_enter count overflow")
            })
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn classify_setup_errno(err: &io::Error) -> IoUringFallbackReason {
    if err.kind() == io::ErrorKind::Unsupported {
        return IoUringFallbackReason::SyscallUnsupported;
    }
    if err.kind() == io::ErrorKind::PermissionDenied {
        return IoUringFallbackReason::PermissionDenied;
    }
    if let Some(code) = err.raw_os_error() {
        if code == libc::ENOSYS {
            return IoUringFallbackReason::SyscallUnsupported;
        }
        if code == libc::EPERM || code == libc::EACCES {
            return IoUringFallbackReason::PermissionDenied;
        }
        if code == libc::ENOMEM
            || code == libc::EMFILE
            || code == libc::ENFILE
            || code == libc::EAGAIN
        {
            return IoUringFallbackReason::ResourceLimit;
        }
        if code == libc::EINVAL {
            return IoUringFallbackReason::InvalidSetup;
        }
    }
    IoUringFallbackReason::InvalidSetup
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn is_runtime_fallback_error(err: &io::Error) -> Option<IoUringFallbackReason> {
    if err.kind() == io::ErrorKind::Unsupported {
        return Some(IoUringFallbackReason::SyscallUnsupported);
    }
    if err.kind() == io::ErrorKind::PermissionDenied {
        return Some(IoUringFallbackReason::PermissionDenied);
    }
    if let Some(code) = err.raw_os_error() {
        if code == libc::ENOSYS {
            return Some(IoUringFallbackReason::SyscallUnsupported);
        }
        if code == libc::EPERM || code == libc::EACCES {
            return Some(IoUringFallbackReason::PermissionDenied);
        }
        if code == libc::EOPNOTSUPP || code == libc::EINVAL {
            return Some(IoUringFallbackReason::RuntimeError);
        }
    }
    None
}

fn unavailable_error(reason: IoUringFallbackReason, detail: &str) -> GuardError {
    GuardError::Io(io::Error::new(
        io::ErrorKind::Unsupported,
        format!("{detail}: {}", reason.as_str()),
    ))
}

#[cfg(any(target_os = "linux", all(unix, test)))]
struct ReadSegment {
    offset: u64,
    ptr: *mut u8,
    len: usize,
    eintr_retries: usize,
    transient_retries: usize,
    completed: bool,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
struct RingRunResult {
    sqes_submitted: usize,
    cqes_completed: usize,
    bytes_read: usize,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
enum RingOutcome {
    Complete(RingRunResult),
    Fallback(IoUringFallbackReason),
}

#[cfg(any(target_os = "linux", all(unix, test)))]
enum BatchProcessAction {
    Continue,
    ReopenAndContinue,
    Fallback(IoUringFallbackReason),
}

/// RAII guard guaranteeing that before `slot_iovecs` or caller `ops` buffers go
/// out of scope (including on error returns or panic unwinds), any requests
/// already submitted to the kernel are drained and dirty rings are closed.
#[cfg(any(target_os = "linux", all(unix, test)))]
struct InFlightGuard<'a> {
    ring_slot: &'a mut Option<Box<dyn RingStorage>>,
    pending_cqes: usize,
    eintr_limit: usize,
    disarmed: bool,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
impl<'a> InFlightGuard<'a> {
    fn new(ring_slot: &'a mut Option<Box<dyn RingStorage>>, eintr_limit: usize) -> Self {
        Self {
            ring_slot,
            pending_cqes: 0,
            eintr_limit,
            disarmed: false,
        }
    }

    fn ring_mut(&mut self) -> Option<&mut (dyn RingStorage + 'static)> {
        self.ring_slot.as_deref_mut()
    }

    fn unsubmitted_sqes(&self) -> u32 {
        let Some(ring) = self.ring_slot.as_deref() else {
            return 0;
        };
        // SAFETY: `ring` owns valid SQ head/tail ring words.
        let (sq_head, sq_tail) = unsafe {
            (
                std::sync::atomic::AtomicU32::from_ptr(ring.sq_head_ptr()),
                std::sync::atomic::AtomicU32::from_ptr(ring.sq_tail_ptr()),
            )
        };
        sq_tail
            .load(Ordering::Relaxed)
            .wrapping_sub(sq_head.load(Ordering::Acquire))
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let unsubmitted = usize::try_from(self.unsubmitted_sqes()).unwrap_or(0);
        let mut in_kernel = self.pending_cqes.saturating_sub(unsubmitted);
        if in_kernel > 0 {
            if let Some(ring) = self.ring_slot.as_deref_mut() {
                drain_raw_cqes_for_abort(ring, &mut in_kernel, self.eintr_limit);
            }
        }
        // Discard dirty/errored/unwound rings so stale unsubmitted SQEs or
        // misaligned pointers are never reused on subsequent calls.
        *self.ring_slot = None;
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn drain_raw_cqes_for_abort(ring: &mut dyn RingStorage, in_kernel: &mut usize, eintr_limit: usize) {
    let cq_mask = ring.cq_mask();
    // SAFETY: `cq_head_ptr` and `cq_tail_ptr` point to valid `u32`-aligned ring atomics
    // owned by `ring` for the duration of this call.
    let (cq_head, cq_tail) = unsafe {
        (
            std::sync::atomic::AtomicU32::from_ptr(ring.cq_head_ptr()),
            std::sync::atomic::AtomicU32::from_ptr(ring.cq_tail_ptr()),
        )
    };
    let mut eintr_left = eintr_limit;
    while *in_kernel > 0 {
        let mut head = cq_head.load(Ordering::Relaxed);
        let tail = cq_tail.load(Ordering::Acquire);
        while head != tail && *in_kernel > 0 {
            let _cqe_idx = usize::try_from(head & cq_mask).unwrap_or(0);
            head = head.wrapping_add(1);
            *in_kernel -= 1;
        }
        cq_head.store(head, Ordering::Release);
        if *in_kernel == 0 {
            break;
        }
        let Ok(min_wait) = u32::try_from(*in_kernel) else {
            break;
        };
        match ring.enter(0, min_wait, IORING_ENTER_GETEVENTS) {
            Ok(_) => {}
            Err(err) if is_eintr_error(&err) && eintr_left > 0 => {
                eintr_left -= 1;
            }
            Err(_) => break,
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
struct RingScratch {
    slot_iovecs: Vec<libc::iovec>,
    slot_to_seg: Vec<usize>,
    free_slots: Vec<usize>,
    ready_queue: std::collections::VecDeque<usize>,
    completed_batch: Vec<IoUringCqe>,
    ring_cap: usize,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
impl RingScratch {
    fn new(ring: &dyn RingStorage, seg_count: usize) -> Self {
        let ring_cap = usize::try_from(ring.sq_entries().min(ring.cq_entries()))
            .unwrap_or(1)
            .max(1);
        Self {
            slot_iovecs: vec![
                libc::iovec {
                    iov_base: std::ptr::null_mut(),
                    iov_len: 0,
                };
                ring_cap
            ],
            slot_to_seg: vec![usize::MAX; ring_cap],
            free_slots: (0..ring_cap).rev().collect(),
            ready_queue: (0..seg_count).collect(),
            completed_batch: Vec::with_capacity(ring_cap),
            ring_cap,
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
struct RingExecContext<'a, FGet, FReopen> {
    get_file: &'a FGet,
    reopen: &'a mut FReopen,
    config: IoUringPrefetchConfig,
    retry_policy: IoRetryPolicy,
    expected_snapshot: Option<&'a FileSnapshot>,
    path_display: &'a str,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn push_sqe_batch(
    ring: &dyn RingStorage,
    file: &File,
    segments: &[ReadSegment],
    scratch: &mut RingScratch,
    pending_cqes: &mut usize,
    total_sqes: &mut usize,
    max_batch_size: usize,
) {
    use std::os::fd::AsRawFd;

    let sq_mask = ring.sq_mask();
    // SAFETY: `ring` owns valid SQ head/tail ring words.
    let (sq_head, sq_tail) = unsafe {
        (
            std::sync::atomic::AtomicU32::from_ptr(ring.sq_head_ptr()),
            std::sync::atomic::AtomicU32::from_ptr(ring.sq_tail_ptr()),
        )
    };
    let mut local_sq_tail = sq_tail.load(Ordering::Relaxed);
    let cur_sq_head = sq_head.load(Ordering::Acquire);
    let sq_used =
        usize::try_from(local_sq_tail.wrapping_sub(cur_sq_head)).unwrap_or(scratch.ring_cap);
    let mut sq_free = usize::try_from(ring.sq_entries())
        .unwrap_or(0)
        .saturating_sub(sq_used);

    let raw_fd = file.as_raw_fd();
    let mut pushed_now = 0usize;
    while sq_free > 0 && pushed_now < max_batch_size {
        let Some(slot) = scratch.free_slots.pop() else {
            break;
        };
        let Some(seg_idx) = scratch.ready_queue.pop_front() else {
            scratch.free_slots.push(slot);
            break;
        };
        let seg = &segments[seg_idx];
        scratch.slot_iovecs[slot] = libc::iovec {
            iov_base: seg.ptr.cast::<libc::c_void>(),
            iov_len: seg.len,
        };
        scratch.slot_to_seg[slot] = seg_idx;

        let sq_slot = usize::try_from(local_sq_tail & sq_mask).unwrap_or(0);
        let iov_addr = u64::try_from(std::ptr::from_ref(&scratch.slot_iovecs[slot]) as usize)
            .unwrap_or(u64::MAX);
        let sqe = IoUringSqe {
            opcode: IORING_OP_READV,
            flags: 0,
            ioprio: 0,
            fd: raw_fd,
            off: seg.offset,
            addr: iov_addr,
            len: 1,
            op_flags: 0,
            user_data: u64::try_from(slot).unwrap_or(u64::MAX),
            buf_index: 0,
            personality: 0,
            splice_fd_in: 0,
            addr3: 0,
            resv2: 0,
        };
        let sq_slot_u32 = u32::try_from(sq_slot).unwrap_or(0);
        // SAFETY: `sq_slot < ring.sq_entries()` because `sq_mask = sq_entries - 1` (power
        // of two) and `sq_free > 0` guarantees the slot is not currently owned by the kernel.
        unsafe {
            std::ptr::write(ring.sqes_ptr().add(sq_slot), sqe);
            std::ptr::write(ring.sq_array_ptr().add(sq_slot), sq_slot_u32);
        }
        local_sq_tail = local_sq_tail.wrapping_add(1);
        sq_free -= 1;
        pushed_now += 1;
        *pending_cqes += 1;
        *total_sqes += 1;
    }

    if pushed_now > 0 {
        sq_tail.store(local_sq_tail, Ordering::Release);
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn submit_and_wait_ring(
    guard: &mut InFlightGuard<'_>,
    min_complete: u32,
    enter_eintr: &mut usize,
    eintr_limit: usize,
) -> Result<Option<IoUringFallbackReason>> {
    let unsubmitted = guard.unsubmitted_sqes();
    if unsubmitted == 0 && min_complete == 0 {
        return Ok(None);
    }
    let flags = if min_complete > 0 {
        IORING_ENTER_GETEVENTS
    } else {
        0
    };
    let Some(ring) = guard.ring_mut() else {
        return Ok(Some(IoUringFallbackReason::RuntimeError));
    };
    match ring.enter(unsubmitted, min_complete, flags) {
        Ok(_) => {
            *enter_eintr = 0;
            Ok(None)
        }
        Err(err) if is_eintr_error(&err) => {
            *enter_eintr += 1;
            if *enter_eintr > eintr_limit {
                return Err(GuardError::Io(err));
            }
            Ok(None)
        }
        Err(err) => {
            if let Some(reason) = is_runtime_fallback_error(&err) {
                return Ok(Some(reason));
            }
            Err(GuardError::Io(err))
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn reap_cqe_batch(ring: &dyn RingStorage, out: &mut Vec<IoUringCqe>, pending_cqes: &mut usize) {
    out.clear();
    let cq_mask = ring.cq_mask();
    // SAFETY: `ring` owns valid CQ head/tail ring words.
    let (cq_head, cq_tail) = unsafe {
        (
            std::sync::atomic::AtomicU32::from_ptr(ring.cq_head_ptr()),
            std::sync::atomic::AtomicU32::from_ptr(ring.cq_tail_ptr()),
        )
    };
    let mut head = cq_head.load(Ordering::Relaxed);
    let tail = cq_tail.load(Ordering::Acquire);
    while head != tail {
        let cq_idx = usize::try_from(head & cq_mask).unwrap_or(0);
        // SAFETY: `head != tail` after `Acquire` load guarantees the kernel finished
        // publishing the CQE at `cq_idx`.
        let cqe = unsafe { std::ptr::read(ring.cq_cqes_ptr().add(cq_idx)) };
        head = head.wrapping_add(1);
        out.push(cqe);
    }
    if !out.is_empty() {
        cq_head.store(head, Ordering::Release);
        *pending_cqes = pending_cqes.saturating_sub(out.len());
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
struct RingProgress {
    total_sqes: usize,
    total_cqes: usize,
    total_bytes: usize,
    enter_eintr: usize,
    eintr_limit: usize,
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn process_completed_cqes<FGet, FReopen>(
    scratch: &mut RingScratch,
    segments: &mut [ReadSegment],
    file: &File,
    progress: &mut RingProgress,
    ctx: &RingExecContext<'_, FGet, FReopen>,
) -> Result<BatchProcessAction> {
    let mut need_reopen = false;
    let mut sleep_dur: Option<std::time::Duration> = None;

    for cqe in scratch.completed_batch.drain(..) {
        progress.total_cqes += 1;
        let slot = usize::try_from(cqe.user_data).unwrap_or(usize::MAX);
        if slot >= scratch.ring_cap || scratch.slot_to_seg[slot] == usize::MAX {
            return Err(GuardError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "io_uring CQE returned invalid slot user_data",
            )));
        }
        let seg_idx = scratch.slot_to_seg[slot];
        scratch.slot_to_seg[slot] = usize::MAX;
        scratch.free_slots.push(slot);

        let seg = &mut segments[seg_idx];
        if cqe.res > 0 {
            let n = usize::try_from(cqe.res).unwrap_or(usize::MAX);
            if n > seg.len {
                return Err(GuardError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "io_uring read returned {n} bytes for {}-byte range",
                        seg.len
                    ),
                )));
            }
            progress.total_bytes = progress.total_bytes.saturating_add(n);
            if n < seg.len {
                let n_u64 = u64::try_from(n).map_err(|_| {
                    GuardError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "io_uring byte count overflow",
                    ))
                })?;
                seg.offset = seg.offset.checked_add(n_u64).ok_or_else(|| {
                    GuardError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "io_uring read offset overflow",
                    ))
                })?;
                // SAFETY: `n < seg.len`, so advancing `seg.ptr` by `n` remains strictly
                // within the original exclusive slice bounds.
                seg.ptr = unsafe { seg.ptr.add(n) };
                seg.len -= n;
                scratch.ready_queue.push_back(seg_idx);
            } else {
                seg.completed = true;
            }
            continue;
        }

        if cqe.res == 0 {
            return Err(eof_with_snapshot_check(
                file,
                ctx.expected_snapshot,
                ctx.path_display,
                "failed to fill io_uring range buffer",
            ));
        }

        let io_err = io::Error::from_raw_os_error(cqe.res.saturating_neg());
        if is_eintr_error(&io_err) {
            if seg.eintr_retries >= progress.eintr_limit {
                return Err(GuardError::Io(io_err));
            }
            seg.eintr_retries += 1;
            scratch.ready_queue.push_back(seg_idx);
        } else if is_eagain_error(&io_err)
            || (ctx.retry_policy.retry_estale && is_estale_error(&io_err))
        {
            if seg.transient_retries >= ctx.retry_policy.max_retries {
                return Err(GuardError::Io(io_err));
            }
            let delay = ctx.retry_policy.backoff_for_attempt(seg.transient_retries);
            sleep_dur = Some(sleep_dur.map_or(delay, |d| d.max(delay)));
            seg.transient_retries += 1;
            if is_estale_error(&io_err) {
                need_reopen = true;
            }
            scratch.ready_queue.push_back(seg_idx);
        } else if let Some(reason) = is_runtime_fallback_error(&io_err) {
            return Ok(BatchProcessAction::Fallback(reason));
        } else {
            return Err(GuardError::Io(io_err));
        }
    }

    if let Some(delay) = sleep_dur {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }
    if need_reopen {
        Ok(BatchProcessAction::ReopenAndContinue)
    } else {
        Ok(BatchProcessAction::Continue)
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn drain_and_reopen_after_estale<FGet, FReopen>(
    guard: &mut InFlightGuard<'_>,
    scratch: &mut RingScratch,
    segments: &mut [ReadSegment],
    ctx: &mut RingExecContext<'_, FGet, FReopen>,
    file: &mut Arc<File>,
    progress: &mut RingProgress,
) -> Result<Option<IoUringFallbackReason>>
where
    FGet: Fn() -> Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    while guard.pending_cqes > 0 {
        let min_wait = u32::try_from(guard.pending_cqes).unwrap_or(1);
        if let Some(reason) = submit_and_wait_ring(
            guard,
            min_wait,
            &mut progress.enter_eintr,
            progress.eintr_limit,
        )? {
            return Ok(Some(reason));
        }
        if let Some(ring) = guard.ring_slot.as_deref_mut() {
            reap_cqe_batch(ring, &mut scratch.completed_batch, &mut guard.pending_cqes);
        }
        match process_completed_cqes(scratch, segments, file, progress, ctx)? {
            BatchProcessAction::Continue | BatchProcessAction::ReopenAndContinue => {}
            BatchProcessAction::Fallback(reason) => return Ok(Some(reason)),
        }
    }

    reopen_with_retry("io_uring reopen", ctx.retry_policy, ctx.reopen)?;
    *file = (ctx.get_file)();
    Ok(None)
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn execute_ring_reads<FGet, FReopen>(
    ring_slot: &mut Option<Box<dyn RingStorage>>,
    segments: &mut [ReadSegment],
    ctx: &mut RingExecContext<'_, FGet, FReopen>,
) -> Result<RingOutcome>
where
    FGet: Fn() -> Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    let eintr_limit = ctx
        .config
        .max_eintr_retries
        .max(ctx.retry_policy.max_retries);
    let mut scratch = {
        let Some(ring) = ring_slot.as_deref() else {
            return Ok(RingOutcome::Fallback(IoUringFallbackReason::RuntimeError));
        };
        RingScratch::new(ring, segments.len())
    };

    let mut guard = InFlightGuard::new(ring_slot, eintr_limit);
    let mut progress = RingProgress {
        total_sqes: 0,
        total_cqes: 0,
        total_bytes: 0,
        enter_eintr: 0,
        eintr_limit,
    };
    let mut file = (ctx.get_file)();

    while !scratch.ready_queue.is_empty() || guard.pending_cqes > 0 {
        if let Some(ring) = guard.ring_slot.as_deref_mut() {
            push_sqe_batch(
                ring,
                &file,
                segments,
                &mut scratch,
                &mut guard.pending_cqes,
                &mut progress.total_sqes,
                ctx.config.max_batch_size,
            );
        }

        let min_complete = if scratch.ready_queue.is_empty() {
            u32::try_from(guard.pending_cqes).unwrap_or(1)
        } else if guard.pending_cqes > 0 {
            1
        } else {
            0
        };
        if let Some(reason) = submit_and_wait_ring(
            &mut guard,
            min_complete,
            &mut progress.enter_eintr,
            progress.eintr_limit,
        )? {
            return Ok(RingOutcome::Fallback(reason));
        }

        if let Some(ring) = guard.ring_slot.as_deref_mut() {
            reap_cqe_batch(ring, &mut scratch.completed_batch, &mut guard.pending_cqes);
        }

        match process_completed_cqes(&mut scratch, segments, &file, &mut progress, ctx)? {
            BatchProcessAction::Continue => {}
            BatchProcessAction::ReopenAndContinue => {
                if let Some(reason) = drain_and_reopen_after_estale(
                    &mut guard,
                    &mut scratch,
                    segments,
                    ctx,
                    &mut file,
                    &mut progress,
                )? {
                    return Ok(RingOutcome::Fallback(reason));
                }
            }
            BatchProcessAction::Fallback(reason) => return Ok(RingOutcome::Fallback(reason)),
        }
    }

    guard.disarm();
    Ok(RingOutcome::Complete(RingRunResult {
        sqes_submitted: progress.total_sqes,
        cqes_completed: progress.total_cqes,
        bytes_read: progress.total_bytes,
    }))
}

/// Optional Linux `io_uring` asynchronous chunk prefetcher strictly gated on
/// [`StorageMedium::SolidState`].
pub struct IoUringPrefetcher {
    medium: StorageMedium,
    config: IoUringPrefetchConfig,
    #[cfg(any(target_os = "linux", all(unix, test)))]
    ring: Mutex<Option<Box<dyn RingStorage>>>,
    telemetry: TelemetryState,
}

impl IoUringPrefetcher {
    /// Construct a new prefetcher for `medium` using `config`.
    ///
    /// On [`StorageMedium::Rotational`], [`StorageMedium::TapeOrOffline`], and
    /// [`StorageMedium::Unknown`], zero `io_uring` syscalls are issued regardless
    /// of `config.fallback_policy`, preserving decoupled sequential protection.
    pub fn new(medium: StorageMedium, config: IoUringPrefetchConfig) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            Self::init_with_backend(medium, config, |entries| {
                LinuxRingStorage::setup(entries).map(|r| Box::new(r) as Box<dyn RingStorage>)
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            config.validate()?;
            let reason = match resolve_static_bypass_reason(medium, config) {
                Some(r) => r,
                None => {
                    if config.fallback_policy == IoUringFallbackPolicy::FailIfUnavailable {
                        return Err(unavailable_error(
                            IoUringFallbackReason::UnsupportedOs,
                            "io_uring is only supported on Linux",
                        ));
                    }
                    IoUringFallbackReason::UnsupportedOs
                }
            };
            Ok(Self {
                medium,
                config,
                #[cfg(all(unix, test))]
                ring: Mutex::new(None),
                telemetry: TelemetryState::new(false, Some(reason)),
            })
        }
    }

    /// Construct a prefetcher inheriting the classified [`StorageMedium`] of `reader`.
    pub fn for_reader(reader: &PositionalReader, config: IoUringPrefetchConfig) -> Result<Self> {
        Self::new(reader.storage_medium(), config)
    }

    #[cfg(any(target_os = "linux", all(unix, test)))]
    fn init_with_backend<F>(
        medium: StorageMedium,
        config: IoUringPrefetchConfig,
        mut setup_fn: F,
    ) -> Result<Self>
    where
        F: FnMut(u32) -> io::Result<Box<dyn RingStorage>>,
    {
        config.validate()?;
        if let Some(reason) = resolve_static_bypass_reason(medium, config) {
            return Ok(Self {
                medium,
                config,
                ring: Mutex::new(None),
                telemetry: TelemetryState::new(false, Some(reason)),
            });
        }
        match setup_fn(config.queue_depth) {
            Ok(ring) => Ok(Self {
                medium,
                config,
                ring: Mutex::new(Some(ring)),
                telemetry: TelemetryState::new(true, None),
            }),
            Err(err) => {
                if config.fallback_policy == IoUringFallbackPolicy::FailIfUnavailable {
                    return Err(GuardError::Io(err));
                }
                let reason = classify_setup_errno(&err);
                Ok(Self {
                    medium,
                    config,
                    ring: Mutex::new(None),
                    telemetry: TelemetryState::new(false, Some(reason)),
                })
            }
        }
    }

    /// Active configuration for this prefetcher.
    pub fn config(&self) -> IoUringPrefetchConfig {
        self.config
    }

    /// Storage medium bound at construction time.
    pub fn storage_medium(&self) -> StorageMedium {
        self.medium
    }

    /// Returns `true` when an `io_uring` ring is initialized and eligible for dispatch.
    pub fn is_io_uring_active(&self) -> bool {
        self.telemetry.ring_available.load(Ordering::Acquire)
    }

    /// Return the current or most recent fallback reason, if any.
    pub fn fallback_reason(&self) -> Option<IoUringFallbackReason> {
        self.telemetry.snapshot().last_fallback_reason
    }

    /// Snapshot cumulative dispatch, SQE/CQE, byte, and fallback telemetry.
    pub fn telemetry(&self) -> IoUringTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    /// Read all `(offset, dst)` ranges through `reader`, using `io_uring` SQE
    /// batching when eligible or falling back safely to `pread`/`preadv`.
    pub fn read_ranges_for_reader(
        &self,
        reader: &PositionalReader,
        ops: &mut [(u64, &mut [u8])],
    ) -> Result<IoUringReadOutcome> {
        self.read_ranges_with_policy(
            || reader.file(),
            || reader.reopen_if_configured(),
            ops,
            reader.retry_policy(),
            Some(reader.snapshot_ref()),
            reader.strict_snapshot(),
            reader.path_display(),
        )
    }

    /// Read multiple `(offset, dst)` ranges with explicit retry and snapshot guards.
    ///
    /// Strictly gates `io_uring` dispatch on [`StorageMedium::SolidState`]; all
    /// other media always execute `read_ranges_preadv_with_policy`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors read_ranges_preadv_with_policy for guarded range reads"
    )]
    pub fn read_ranges_with_policy<FGet, FReopen>(
        &self,
        get_file: FGet,
        mut reopen: FReopen,
        ops: &mut [(u64, &mut [u8])],
        retry_policy: IoRetryPolicy,
        expected_snapshot: Option<&FileSnapshot>,
        strict_snapshot: bool,
        path_display: &str,
    ) -> Result<IoUringReadOutcome>
    where
        FGet: Fn() -> Arc<File>,
        FReopen: FnMut() -> Result<()>,
    {
        let (non_empty_ranges, total_bytes) = measure_non_empty_ranges(ops);
        if non_empty_ranges == 0 {
            return Ok(IoUringReadOutcome {
                mode: self.current_fallback_dispatch_mode(None),
                sqes_submitted: 0,
                cqes_completed: 0,
                bytes_read: 0,
            });
        }

        if let Some(reason) =
            resolve_pre_dispatch_reason(self.medium, self.config, non_empty_ranges)
        {
            return self.run_positioned_fallback(
                get_file,
                &mut reopen,
                ops,
                retry_policy,
                expected_snapshot,
                strict_snapshot,
                path_display,
                reason,
                total_bytes,
            );
        }

        #[cfg(any(target_os = "linux", all(unix, test)))]
        if let Some(outcome) = self.try_dispatch_ring(
            &get_file,
            &mut reopen,
            ops,
            retry_policy,
            expected_snapshot,
            strict_snapshot,
            path_display,
            total_bytes,
        )? {
            return Ok(outcome);
        }

        let reason = self
            .telemetry
            .snapshot()
            .last_fallback_reason
            .or_else(|| self.telemetry.snapshot().initial_fallback_reason)
            .unwrap_or(IoUringFallbackReason::UnsupportedOs);
        if self.config.fallback_policy == IoUringFallbackPolicy::FailIfUnavailable {
            return Err(unavailable_error(reason, "io_uring unavailable"));
        }
        self.run_positioned_fallback(
            get_file,
            &mut reopen,
            ops,
            retry_policy,
            expected_snapshot,
            strict_snapshot,
            path_display,
            reason,
            total_bytes,
        )
    }

    #[cfg(any(target_os = "linux", all(unix, test)))]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards guarded range context into the locked io_uring ring"
    )]
    fn try_dispatch_ring<FGet, FReopen>(
        &self,
        get_file: &FGet,
        reopen: &mut FReopen,
        ops: &mut [(u64, &mut [u8])],
        retry_policy: IoRetryPolicy,
        expected_snapshot: Option<&FileSnapshot>,
        strict_snapshot: bool,
        path_display: &str,
        total_bytes: usize,
    ) -> Result<Option<IoUringReadOutcome>>
    where
        FGet: Fn() -> Arc<File>,
        FReopen: FnMut() -> Result<()>,
    {
        if strict_snapshot {
            if let Some(expected) = expected_snapshot {
                let file = get_file();
                check_snapshot(&file, expected, path_display)?;
            }
        }

        let mut ring_guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if ring_guard.is_none() {
            return Ok(None);
        }

        let mut segments = build_read_segments(ops, self.config.max_sqe_bytes)?;
        let mut ctx = RingExecContext {
            get_file,
            reopen,
            config: self.config,
            retry_policy,
            expected_snapshot,
            path_display,
        };
        struct RingDisableTelemetryOnDrop<'a> {
            telemetry: &'a TelemetryState,
            disarmed: bool,
        }
        impl Drop for RingDisableTelemetryOnDrop<'_> {
            fn drop(&mut self) {
                if !self.disarmed {
                    self.telemetry
                        .mark_ring_disabled(IoUringFallbackReason::RuntimeError);
                }
            }
        }

        let mut tel_guard = RingDisableTelemetryOnDrop {
            telemetry: &self.telemetry,
            disarmed: false,
        };
        let exec_res = execute_ring_reads(&mut ring_guard, &mut segments, &mut ctx);
        if exec_res.is_ok() {
            tel_guard.disarmed = true;
        }
        drop(tel_guard);
        match exec_res? {
            RingOutcome::Complete(res) => {
                self.telemetry.record_io_uring(
                    res.sqes_submitted,
                    res.cqes_completed,
                    res.bytes_read,
                );
                Ok(Some(IoUringReadOutcome {
                    mode: IoUringDispatchMode::IoUring,
                    sqes_submitted: res.sqes_submitted,
                    cqes_completed: res.cqes_completed,
                    bytes_read: res.bytes_read,
                }))
            }
            RingOutcome::Fallback(reason) => {
                *ring_guard = None;
                self.telemetry.mark_ring_disabled(reason);
                drop(ring_guard);
                if self.config.fallback_policy == IoUringFallbackPolicy::FailIfUnavailable {
                    return Err(unavailable_error(reason, "io_uring runtime fallback"));
                }
                finish_remaining_segments_positioned(
                    get_file,
                    reopen,
                    &segments,
                    retry_policy,
                    expected_snapshot,
                    path_display,
                )?;
                self.telemetry.record_fallback(reason, total_bytes);
                Ok(Some(IoUringReadOutcome {
                    mode: IoUringDispatchMode::PositionedReadFallback(reason),
                    sqes_submitted: 0,
                    cqes_completed: 0,
                    bytes_read: total_bytes,
                }))
            }
        }
    }

    fn current_fallback_dispatch_mode(
        &self,
        override_reason: Option<IoUringFallbackReason>,
    ) -> IoUringDispatchMode {
        if self.is_io_uring_active() && override_reason.is_none() {
            IoUringDispatchMode::IoUring
        } else {
            let reason = override_reason
                .or_else(|| self.telemetry.snapshot().last_fallback_reason)
                .unwrap_or(IoUringFallbackReason::UnsupportedOs);
            IoUringDispatchMode::PositionedReadFallback(reason)
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards guarded positional read arguments for safe fallback"
    )]
    fn run_positioned_fallback<FGet, FReopen>(
        &self,
        get_file: FGet,
        reopen: &mut FReopen,
        ops: &mut [(u64, &mut [u8])],
        retry_policy: IoRetryPolicy,
        expected_snapshot: Option<&FileSnapshot>,
        strict_snapshot: bool,
        path_display: &str,
        reason: IoUringFallbackReason,
        total_bytes: usize,
    ) -> Result<IoUringReadOutcome>
    where
        FGet: Fn() -> Arc<File>,
        FReopen: FnMut() -> Result<()>,
    {
        read_ranges_preadv_with_policy(
            get_file,
            reopen,
            ops,
            retry_policy,
            expected_snapshot,
            strict_snapshot,
            path_display,
        )?;
        self.telemetry.record_fallback(reason, total_bytes);
        Ok(IoUringReadOutcome {
            mode: IoUringDispatchMode::PositionedReadFallback(reason),
            sqes_submitted: 0,
            cqes_completed: 0,
            bytes_read: total_bytes,
        })
    }
}

fn resolve_static_bypass_reason(
    medium: StorageMedium,
    config: IoUringPrefetchConfig,
) -> Option<IoUringFallbackReason> {
    if medium != StorageMedium::SolidState {
        Some(IoUringFallbackReason::NonSolidStateMedium(medium))
    } else if !config.enabled {
        Some(IoUringFallbackReason::DisabledByConfig)
    } else {
        None
    }
}

fn resolve_pre_dispatch_reason(
    medium: StorageMedium,
    config: IoUringPrefetchConfig,
    non_empty_ranges: usize,
) -> Option<IoUringFallbackReason> {
    if let Some(reason) = resolve_static_bypass_reason(medium, config) {
        return Some(reason);
    }
    (non_empty_ranges < config.min_batch_ranges)
        .then_some(IoUringFallbackReason::BelowBatchThreshold)
}

fn measure_non_empty_ranges(ops: &[(u64, &mut [u8])]) -> (usize, usize) {
    let mut non_empty = 0usize;
    let mut total_bytes = 0usize;
    for (_, dst) in ops {
        if !dst.is_empty() {
            non_empty += 1;
            total_bytes = total_bytes.saturating_add(dst.len());
        }
    }
    (non_empty, total_bytes)
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn build_read_segments(
    ops: &mut [(u64, &mut [u8])],
    max_sqe_bytes: usize,
) -> Result<Vec<ReadSegment>> {
    let chunk_cap = max_sqe_bytes.clamp(1, MAX_IO_URING_SQE_BYTES);
    let mut segments = Vec::with_capacity(ops.len());
    for (offset, dst) in ops.iter_mut() {
        let mut cur_off = *offset;
        let mut rem = dst.len();
        let mut ptr = dst.as_mut_ptr();
        while rem > 0 {
            let take = rem.min(chunk_cap);
            let take_u64 = u64::try_from(take).map_err(|_| {
                GuardError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "io_uring range length overflow",
                ))
            })?;
            let next_off = cur_off.checked_add(take_u64).ok_or_else(|| {
                GuardError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "io_uring read offset overflow",
                ))
            })?;
            segments.push(ReadSegment {
                offset: cur_off,
                ptr,
                len: take,
                eintr_retries: 0,
                transient_retries: 0,
                completed: false,
            });
            cur_off = next_off;
            // SAFETY: `take <= rem` stays strictly within `dst` bounds.
            ptr = unsafe { ptr.add(take) };
            rem -= take;
        }
    }
    segments.sort_unstable_by_key(|seg| seg.offset);
    Ok(segments)
}

#[cfg(any(target_os = "linux", all(unix, test)))]
fn finish_remaining_segments_positioned<FGet, FReopen>(
    get_file: &FGet,
    reopen: &mut FReopen,
    segments: &[ReadSegment],
    retry_policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    path_display: &str,
) -> Result<()>
where
    FGet: Fn() -> Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    let mut fallback_ops: Vec<(u64, &mut [u8])> = Vec::new();
    for seg in segments {
        if !seg.completed && seg.len > 0 {
            // SAFETY: `InFlightGuard` drained/stopped kernel access before this call and
            // every unfinished `seg` points to an exclusive sub-slice of `ops`.
            let slice = unsafe { slice::from_raw_parts_mut(seg.ptr, seg.len) };
            fallback_ops.push((seg.offset, slice));
        }
    }
    if !fallback_ops.is_empty() {
        read_ranges_preadv_with_policy(
            get_file,
            reopen,
            &mut fallback_ops,
            retry_policy,
            expected_snapshot,
            false,
            path_display,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::FileOpenPolicy;

    fn make_pattern_file(len: usize) -> (tempfile::TempDir, std::path::PathBuf, Vec<u8>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pattern.bin");
        let data: Vec<u8> = (0..len)
            .map(|i| u8::try_from((i * 31 + 7) % 251).unwrap())
            .collect();
        std::fs::write(&path, &data).unwrap();
        (dir, path, data)
    }

    #[test]
    fn config_validation_rejects_invalid_queue_depth_and_limits() {
        assert!(IoUringPrefetchConfig::default().validate().is_ok());
        assert!(IoUringPrefetchConfig::disabled().validate().is_ok());

        for bad_depth in [0, 3, 6, 12] {
            let cfg = IoUringPrefetchConfig {
                queue_depth: bad_depth,
                ..IoUringPrefetchConfig::default()
            };
            assert!(matches!(cfg.validate(), Err(GuardError::InvalidPolicy(_))));
        }

        let zero_batch = IoUringPrefetchConfig {
            max_batch_size: 0,
            ..IoUringPrefetchConfig::default()
        };
        assert!(matches!(
            zero_batch.validate(),
            Err(GuardError::InvalidPolicy(_))
        ));

        let zero_sqe = IoUringPrefetchConfig {
            max_sqe_bytes: 0,
            ..IoUringPrefetchConfig::default()
        };
        assert!(matches!(
            zero_sqe.validate(),
            Err(GuardError::InvalidPolicy(_))
        ));

        let huge_sqe = IoUringPrefetchConfig {
            max_sqe_bytes: MAX_IO_URING_SQE_BYTES + 1,
            ..IoUringPrefetchConfig::default()
        };
        assert!(matches!(
            huge_sqe.validate(),
            Err(GuardError::InvalidPolicy(_))
        ));

        let zero_min = IoUringPrefetchConfig {
            min_batch_ranges: 0,
            ..IoUringPrefetchConfig::default()
        };
        assert!(matches!(
            zero_min.validate(),
            Err(GuardError::InvalidPolicy(_))
        ));

        let zero_eintr = IoUringPrefetchConfig {
            max_eintr_retries: 0,
            ..IoUringPrefetchConfig::default()
        };
        assert!(matches!(
            zero_eintr.validate(),
            Err(GuardError::InvalidPolicy(_))
        ));
    }

    #[test]
    fn native_probe_and_reader_integration_parity() {
        let (_dir, path, data) = make_pattern_file(16 * 1024);
        let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();

        let ssd_prefetcher =
            IoUringPrefetcher::new(StorageMedium::SolidState, IoUringPrefetchConfig::default())
                .unwrap();
        let reader_prefetcher = reader
            .io_uring_prefetcher(IoUringPrefetchConfig::default())
            .unwrap();

        for medium in [
            StorageMedium::Rotational,
            StorageMedium::TapeOrOffline,
            StorageMedium::Unknown,
        ] {
            let strict_non_ssd = IoUringPrefetcher::new(
                medium,
                IoUringPrefetchConfig {
                    fallback_policy: IoUringFallbackPolicy::FailIfUnavailable,
                    ..IoUringPrefetchConfig::default()
                },
            )
            .unwrap();
            assert!(!strict_non_ssd.is_io_uring_active());
            assert_eq!(
                strict_non_ssd.fallback_reason(),
                Some(IoUringFallbackReason::NonSolidStateMedium(medium))
            );
            let mut buf_a = vec![0u8; 256];
            let mut buf_b = vec![0u8; 128];
            let outcome = strict_non_ssd
                .read_ranges_for_reader(
                    &reader,
                    &mut [
                        (1024u64, buf_a.as_mut_slice()),
                        (64u64, buf_b.as_mut_slice()),
                    ],
                )
                .unwrap();
            assert_eq!(
                outcome.mode,
                IoUringDispatchMode::PositionedReadFallback(
                    IoUringFallbackReason::NonSolidStateMedium(medium)
                )
            );
            assert_eq!(buf_a, data[1024..1280]);
            assert_eq!(buf_b, data[64..192]);
        }

        let ranges = [
            (12000usize, 512usize),
            (64usize, 128usize),
            (4096usize, 1024usize),
        ];
        for prefetcher in [&ssd_prefetcher, &reader_prefetcher] {
            let mut got: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0u8; len]).collect();
            let mut sync: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0u8; len]).collect();
            let mut got_ops: Vec<(u64, &mut [u8])> = ranges
                .iter()
                .zip(got.iter_mut())
                .map(|(&(off, _), b)| (u64::try_from(off).unwrap(), b.as_mut_slice()))
                .collect();
            let mut sync_ops: Vec<(u64, &mut [u8])> = ranges
                .iter()
                .zip(sync.iter_mut())
                .map(|(&(off, _), b)| (u64::try_from(off).unwrap(), b.as_mut_slice()))
                .collect();

            let outcome = reader
                .read_ranges_with_io_uring(prefetcher, &mut got_ops)
                .unwrap();
            reader.read_ranges_into(&mut sync_ops).unwrap();

            for (i, &(off, len)) in ranges.iter().enumerate() {
                assert_eq!(got[i], sync[i]);
                assert_eq!(got[i], data[off..off + len]);
            }
            if prefetcher.is_io_uring_active() {
                assert_eq!(outcome.mode, IoUringDispatchMode::IoUring);
                assert!(outcome.sqes_submitted >= ranges.len());
                assert_eq!(outcome.sqes_submitted, outcome.cqes_completed);
            } else {
                assert!(matches!(
                    outcome.mode,
                    IoUringDispatchMode::PositionedReadFallback(_)
                ));
            }
        }

        assert_eq!(
            IoUringFallbackReason::SyscallUnsupported.as_str(),
            "syscall_unsupported"
        );
        assert_eq!(
            IoUringFallbackReason::PermissionDenied.as_str(),
            "permission_denied"
        );
        assert_eq!(
            IoUringFallbackReason::NonSolidStateMedium(StorageMedium::Rotational).as_str(),
            "non_ssd_rotational"
        );
        assert_eq!(
            IoUringFallbackReason::NonSolidStateMedium(StorageMedium::TapeOrOffline).as_str(),
            "non_ssd_tape_or_offline"
        );

        let disabled =
            IoUringPrefetcher::new(StorageMedium::SolidState, IoUringPrefetchConfig::disabled())
                .unwrap();
        assert!(!disabled.is_io_uring_active());
        assert_eq!(
            disabled.fallback_reason(),
            Some(IoUringFallbackReason::DisabledByConfig)
        );

        if !ssd_prefetcher.is_io_uring_active() {
            let strict_ssd = IoUringPrefetcher::new(
                StorageMedium::SolidState,
                IoUringPrefetchConfig {
                    fallback_policy: IoUringFallbackPolicy::FailIfUnavailable,
                    ..IoUringPrefetchConfig::default()
                },
            );
            assert!(matches!(strict_ssd, Err(GuardError::Io(_))));
        }
    }

    #[cfg(unix)]
    mod unix_ring_tests {
        use super::*;
        use std::collections::VecDeque;
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::AtomicUsize;

        macro_rules! delegate_ring_storage {
            ($ty:ty, $field:tt, |$self_var:ident, $to_submit:ident, $min_complete:ident, $flags:ident| $enter_body:block) => {
                impl RingStorage for $ty {
                    fn sq_head_ptr(&self) -> *mut u32 {
                        self.$field.sq_head_ptr()
                    }
                    fn sq_tail_ptr(&self) -> *mut u32 {
                        self.$field.sq_tail_ptr()
                    }
                    fn sq_mask(&self) -> u32 {
                        self.$field.sq_mask()
                    }
                    fn sq_entries(&self) -> u32 {
                        self.$field.sq_entries()
                    }
                    fn sq_array_ptr(&self) -> *mut u32 {
                        self.$field.sq_array_ptr()
                    }
                    fn sqes_ptr(&self) -> *mut IoUringSqe {
                        self.$field.sqes_ptr()
                    }
                    fn cq_head_ptr(&self) -> *mut u32 {
                        self.$field.cq_head_ptr()
                    }
                    fn cq_tail_ptr(&self) -> *mut u32 {
                        self.$field.cq_tail_ptr()
                    }
                    fn cq_mask(&self) -> u32 {
                        self.$field.cq_mask()
                    }
                    fn cq_entries(&self) -> u32 {
                        self.$field.cq_entries()
                    }
                    fn cq_cqes_ptr(&self) -> *mut IoUringCqe {
                        self.$field.cq_cqes_ptr()
                    }
                    fn enter(
                        &mut $self_var,
                        $to_submit: u32,
                        $min_complete: u32,
                        $flags: u32,
                    ) -> io::Result<u32> {
                        $enter_body
                    }
                }
            };
        }

        struct SimulatedRing {
            file: Arc<File>,
            sq_head: Box<u32>,
            sq_tail: Box<u32>,
            sq_mask: u32,
            sq_entries: u32,
            sq_array: Vec<u32>,
            sqes: Vec<IoUringSqe>,
            cq_head: Box<u32>,
            cq_tail: Box<u32>,
            cq_mask: u32,
            cq_entries: u32,
            cq_cqes: Vec<IoUringCqe>,
            reverse_cqes: bool,
            max_chunk_per_cqe: Option<usize>,
            inject_eintr_once: bool,
            inject_runtime_errno: Option<i32>,
            calls: usize,
        }

        impl SimulatedRing {
            fn new(file: Arc<File>, entries: u32) -> Self {
                let n = usize::try_from(entries).unwrap();
                Self {
                    file,
                    sq_head: Box::new(0),
                    sq_tail: Box::new(0),
                    sq_mask: entries - 1,
                    sq_entries: entries,
                    sq_array: vec![0; n],
                    sqes: vec![IoUringSqe::default(); n],
                    cq_head: Box::new(0),
                    cq_tail: Box::new(0),
                    cq_mask: entries - 1,
                    cq_entries: entries,
                    cq_cqes: vec![IoUringCqe::default(); n],
                    reverse_cqes: true,
                    max_chunk_per_cqe: None,
                    inject_eintr_once: false,
                    inject_runtime_errno: None,
                    calls: 0,
                }
            }

            fn fulfill_sqe(&self, sqe: &IoUringSqe) -> IoUringCqe {
                assert_eq!(sqe.opcode, IORING_OP_READV);
                assert_eq!(sqe.len, 1);
                // SAFETY: `sqe.addr` points to a valid `libc::iovec` in `slot_iovecs`.
                let iov = unsafe { std::ptr::read(sqe.addr as *const libc::iovec) };
                let cap = self
                    .max_chunk_per_cqe
                    .map_or(iov.iov_len, |m| iov.iov_len.min(m));
                // SAFETY: `iov.iov_base..iov.iov_base + cap` is an exclusive mutable slice.
                let dst = unsafe { slice::from_raw_parts_mut(iov.iov_base.cast::<u8>(), cap) };
                let res = match self.file.read_at(dst, sqe.off) {
                    Ok(n) => i32::try_from(n).unwrap(),
                    Err(e) => -e.raw_os_error().unwrap_or(libc::EIO),
                };
                IoUringCqe {
                    user_data: sqe.user_data,
                    res,
                    flags: 0,
                }
            }

            fn push_cqe(&mut self, cqe: IoUringCqe) {
                let cq_idx = (*self.cq_tail & self.cq_mask) as usize;
                self.cq_cqes[cq_idx] = cqe;
                *self.cq_tail = self.cq_tail.wrapping_add(1);
            }
        }

        impl RingStorage for SimulatedRing {
            fn sq_head_ptr(&self) -> *mut u32 {
                std::ptr::from_ref(self.sq_head.as_ref()).cast_mut()
            }
            fn sq_tail_ptr(&self) -> *mut u32 {
                std::ptr::from_ref(self.sq_tail.as_ref()).cast_mut()
            }
            fn sq_mask(&self) -> u32 {
                self.sq_mask
            }
            fn sq_entries(&self) -> u32 {
                self.sq_entries
            }
            fn sq_array_ptr(&self) -> *mut u32 {
                self.sq_array.as_ptr().cast_mut()
            }
            fn sqes_ptr(&self) -> *mut IoUringSqe {
                self.sqes.as_ptr().cast_mut()
            }
            fn cq_head_ptr(&self) -> *mut u32 {
                std::ptr::from_ref(self.cq_head.as_ref()).cast_mut()
            }
            fn cq_tail_ptr(&self) -> *mut u32 {
                std::ptr::from_ref(self.cq_tail.as_ref()).cast_mut()
            }
            fn cq_mask(&self) -> u32 {
                self.cq_mask
            }
            fn cq_entries(&self) -> u32 {
                self.cq_entries
            }
            fn cq_cqes_ptr(&self) -> *mut IoUringCqe {
                self.cq_cqes.as_ptr().cast_mut()
            }
            fn enter(&mut self, to_submit: u32, min_complete: u32, flags: u32) -> io::Result<u32> {
                self.calls += 1;
                if self.inject_eintr_once {
                    self.inject_eintr_once = false;
                    return Err(io::Error::from_raw_os_error(libc::EINTR));
                }
                if let Some(code) = self.inject_runtime_errno.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }

                let mut produced: VecDeque<IoUringCqe> = VecDeque::new();
                let mut head = *self.sq_head;
                let tail = *self.sq_tail;
                let mut consumed = 0u32;
                while head != tail && consumed < to_submit {
                    let arr_idx = (head & self.sq_mask) as usize;
                    let sqe_idx = (self.sq_array[arr_idx] & self.sq_mask) as usize;
                    let sqe = self.sqes[sqe_idx];
                    produced.push_back(self.fulfill_sqe(&sqe));
                    head = head.wrapping_add(1);
                    consumed += 1;
                }
                *self.sq_head = head;

                if self.reverse_cqes {
                    for cqe in produced.into_iter().rev() {
                        self.push_cqe(cqe);
                    }
                } else {
                    for cqe in produced {
                        self.push_cqe(cqe);
                    }
                }
                let available_cqes = (*self.cq_tail).wrapping_sub(*self.cq_head);
                if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete > available_cqes {
                    panic!(
                        "simulated io_uring_enter would deadlock: min_complete={min_complete} > available_cqes={available_cqes}"
                    );
                }
                Ok(consumed)
            }
        }

        #[test]
        fn strict_solid_state_gating_never_probes_non_ssd_media() {
            let (_dir, path, data) = make_pattern_file(4096);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();

            for medium in [
                StorageMedium::Rotational,
                StorageMedium::TapeOrOffline,
                StorageMedium::Unknown,
            ] {
                let probe_calls = AtomicUsize::new(0);
                let strict_cfg = IoUringPrefetchConfig {
                    fallback_policy: IoUringFallbackPolicy::FailIfUnavailable,
                    ..IoUringPrefetchConfig::default()
                };
                let prefetcher = IoUringPrefetcher::init_with_backend(medium, strict_cfg, |_| {
                    probe_calls.fetch_add(1, Ordering::SeqCst);
                    Err(io::Error::from_raw_os_error(libc::ENOSYS))
                })
                .unwrap();

                assert_eq!(probe_calls.load(Ordering::SeqCst), 0);
                assert!(!prefetcher.is_io_uring_active());
                let mut buf = vec![0u8; 128];
                let outcome = prefetcher
                    .read_ranges_for_reader(&reader, &mut [(64u64, buf.as_mut_slice())])
                    .unwrap();
                assert_eq!(
                    outcome.mode,
                    IoUringDispatchMode::PositionedReadFallback(
                        IoUringFallbackReason::NonSolidStateMedium(medium)
                    )
                );
                assert_eq!(buf, data[64..192]);
            }
        }

        #[test]
        fn simulated_eperm_enosys_and_enomem_trigger_safe_fallback() {
            let (_dir, path, data) = make_pattern_file(4096);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();

            for (errno, expected_reason) in [
                (libc::EPERM, IoUringFallbackReason::PermissionDenied),
                (libc::EACCES, IoUringFallbackReason::PermissionDenied),
                (libc::ENOSYS, IoUringFallbackReason::SyscallUnsupported),
                (libc::ENOMEM, IoUringFallbackReason::ResourceLimit),
            ] {
                let prefetcher = IoUringPrefetcher::init_with_backend(
                    StorageMedium::SolidState,
                    IoUringPrefetchConfig::default(),
                    |_| Err(io::Error::from_raw_os_error(errno)),
                )
                .unwrap();
                assert!(!prefetcher.is_io_uring_active());
                assert_eq!(prefetcher.fallback_reason(), Some(expected_reason));

                let mut got_a = vec![0u8; 300];
                let mut got_b = vec![0u8; 200];
                let mut ops = vec![
                    (2048u64, got_a.as_mut_slice()),
                    (128u64, got_b.as_mut_slice()),
                ];
                let outcome = prefetcher
                    .read_ranges_for_reader(&reader, &mut ops)
                    .unwrap();
                assert_eq!(
                    outcome.mode,
                    IoUringDispatchMode::PositionedReadFallback(expected_reason)
                );
                assert_eq!(got_a, data[2048..2348]);
                assert_eq!(got_b, data[128..328]);

                let snap = prefetcher.telemetry();
                assert_eq!(snap.positioned_fallbacks, 1);
                assert_eq!(snap.io_uring_dispatches, 0);
                assert_eq!(snap.bytes_read, 500);

                let strict_cfg = IoUringPrefetchConfig {
                    fallback_policy: IoUringFallbackPolicy::FailIfUnavailable,
                    ..IoUringPrefetchConfig::default()
                };
                let strict_err = IoUringPrefetcher::init_with_backend(
                    StorageMedium::SolidState,
                    strict_cfg,
                    |_| Err(io::Error::from_raw_os_error(errno)),
                );
                assert!(matches!(strict_err, Err(GuardError::Io(_))));
            }
        }

        #[test]
        fn simulated_ring_matches_sync_reads_across_single_and_out_of_order_ranges() {
            let (_dir, path, data) = make_pattern_file(8192);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();
            let file = reader.file();

            let cfg = IoUringPrefetchConfig {
                enabled: true,
                queue_depth: 4,
                max_batch_size: 3,
                max_sqe_bytes: 128,
                min_batch_ranges: 1,
                max_eintr_retries: 8,
                fallback_policy: IoUringFallbackPolicy::FailIfUnavailable,
            };
            let prefetcher =
                IoUringPrefetcher::init_with_backend(StorageMedium::SolidState, cfg, |entries| {
                    let mut sim = SimulatedRing::new(Arc::clone(&file), entries);
                    sim.max_chunk_per_cqe = Some(47);
                    sim.inject_eintr_once = true;
                    Ok(Box::new(sim) as Box<dyn RingStorage>)
                })
                .unwrap();
            assert!(prefetcher.is_io_uring_active());

            let mut ring_single = vec![0u8; 290];
            let mut sync_single = vec![0u8; 290];
            let single_outcome = prefetcher
                .read_ranges_for_reader(&reader, &mut [(513u64, ring_single.as_mut_slice())])
                .unwrap();
            reader
                .read_ranges_into(&mut [(513u64, sync_single.as_mut_slice())])
                .unwrap();
            assert_eq!(single_outcome.mode, IoUringDispatchMode::IoUring);
            assert_eq!(ring_single, sync_single);
            assert_eq!(ring_single, data[513..803]);

            let specs = [
                (6000usize, 350usize),
                (10usize, 40usize),
                (500usize, 0usize),
                (25usize, 180usize),
                (4096usize, 256usize),
                (1500usize, 99usize),
                (7100usize, 500usize),
            ];
            let mut ring_bufs: Vec<Vec<u8>> =
                specs.iter().map(|&(_, len)| vec![0u8; len]).collect();
            let mut sync_bufs: Vec<Vec<u8>> =
                specs.iter().map(|&(_, len)| vec![0u8; len]).collect();
            let mut ring_ops: Vec<(u64, &mut [u8])> = specs
                .iter()
                .zip(ring_bufs.iter_mut())
                .map(|(&(off, _), buf)| (u64::try_from(off).unwrap(), buf.as_mut_slice()))
                .collect();
            let mut sync_ops: Vec<(u64, &mut [u8])> = specs
                .iter()
                .zip(sync_bufs.iter_mut())
                .map(|(&(off, _), buf)| (u64::try_from(off).unwrap(), buf.as_mut_slice()))
                .collect();

            let multi_outcome = prefetcher
                .read_ranges_for_reader(&reader, &mut ring_ops)
                .unwrap();
            reader.read_ranges_into(&mut sync_ops).unwrap();

            assert_eq!(multi_outcome.mode, IoUringDispatchMode::IoUring);
            assert!(multi_outcome.sqes_submitted >= 6);
            assert_eq!(multi_outcome.sqes_submitted, multi_outcome.cqes_completed);
            for (i, &(off, len)) in specs.iter().enumerate() {
                assert_eq!(ring_bufs[i], sync_bufs[i]);
                assert_eq!(ring_bufs[i], data[off..off + len]);
            }

            let snap = prefetcher.telemetry();
            assert_eq!(snap.io_uring_dispatches, 2);
            assert_eq!(snap.positioned_fallbacks, 0);
            assert!(snap.ring_available);
        }

        #[test]
        fn simulated_ring_handles_truncation_snapshot_drift_and_runtime_fallback() {
            let (_dir, path, data) = make_pattern_file(4096);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();
            let file = reader.file();

            // First SQE succeeds, second triggers EINVAL runtime fallback; telemetry
            // must record full `total_bytes` matching `outcome.bytes_read`.
            struct PartialRuntimeFallbackRing {
                inner: SimulatedRing,
                remaining_ok: usize,
            }
            delegate_ring_storage!(
                PartialRuntimeFallbackRing,
                inner,
                |self, to_submit, min_complete, flags| {
                    if self.remaining_ok == 0 {
                        return Err(io::Error::from_raw_os_error(libc::EPERM));
                    }
                    self.remaining_ok -= 1;
                    self.inner.enter(to_submit, min_complete, flags)
                }
            );

            let cfg = IoUringPrefetchConfig {
                max_batch_size: 1,
                ..IoUringPrefetchConfig::default()
            };
            let prefetcher =
                IoUringPrefetcher::init_with_backend(StorageMedium::SolidState, cfg, |entries| {
                    let mut sim = SimulatedRing::new(Arc::clone(&file), entries);
                    sim.reverse_cqes = false;
                    Ok(Box::new(PartialRuntimeFallbackRing {
                        inner: sim,
                        remaining_ok: 1,
                    }))
                })
                .unwrap();

            let mut got_a = vec![0u8; 256];
            let mut got_b = vec![0u8; 256];
            let mut ops = vec![
                (1000u64, got_a.as_mut_slice()),
                (100u64, got_b.as_mut_slice()),
            ];
            let outcome = prefetcher
                .read_ranges_for_reader(&reader, &mut ops)
                .unwrap();
            assert_eq!(
                outcome.mode,
                IoUringDispatchMode::PositionedReadFallback(
                    IoUringFallbackReason::PermissionDenied
                )
            );
            assert_eq!(outcome.bytes_read, 512);
            assert_eq!(prefetcher.telemetry().bytes_read, 512);
            assert!(!prefetcher.is_io_uring_active());
            assert_eq!(got_a, data[1000..1256]);
            assert_eq!(got_b, data[100..356]);

            // Overflowing offset + len returns InvalidInput instead of clamping.
            let ovf_prefetcher = IoUringPrefetcher::init_with_backend(
                StorageMedium::SolidState,
                IoUringPrefetchConfig::default(),
                |entries| Ok(Box::new(SimulatedRing::new(Arc::clone(&file), entries))),
            )
            .unwrap();
            let mut ovf_buf = vec![0u8; 32];
            let ovf_err = ovf_prefetcher
                .read_ranges_for_reader(&reader, &mut [(u64::MAX - 8, ovf_buf.as_mut_slice())])
                .unwrap_err();
            assert!(matches!(
                ovf_err,
                GuardError::Io(ref e) if e.kind() == io::ErrorKind::InvalidInput
            ));
            // Input validation fails before touching the ring, so the ring stays active.
            assert!(ovf_prefetcher.is_io_uring_active());

            // Truncated file triggers FileModifiedExternally via snapshot check.
            let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            writer.set_len(128).unwrap();
            drop(writer);
            let trunc_file = reader.file();
            let trunc_prefetcher = IoUringPrefetcher::init_with_backend(
                StorageMedium::SolidState,
                IoUringPrefetchConfig::default(),
                |entries| {
                    Ok(Box::new(SimulatedRing::new(
                        Arc::clone(&trunc_file),
                        entries,
                    )))
                },
            )
            .unwrap();
            let mut eof_buf = vec![0u8; 64];
            let err = trunc_prefetcher
                .read_ranges_for_reader(&reader, &mut [(1024u64, eof_buf.as_mut_slice())])
                .unwrap_err();
            assert!(matches!(err, GuardError::FileModifiedExternally { .. }));
        }

        #[test]
        fn simulated_ring_preserves_completed_cqes_and_slots_across_estale_reopen() {
            let (_dir, path, data) = make_pattern_file(4096);
            let reader = PositionalReader::open(
                &path,
                FileOpenPolicy {
                    retry: IoRetryPolicy {
                        max_retries: 2,
                        initial_backoff: std::time::Duration::ZERO,
                        max_backoff: std::time::Duration::ZERO,
                        retry_estale: true,
                    },
                    ..FileOpenPolicy::default()
                },
            )
            .unwrap();

            // Submit 3 SQEs together: first enter returns CQE0 (ok) + CQE1 (-ESTALE),
            // leaving CQE2 in flight in the kernel; second enter (during ESTALE drain)
            // delivers CQE2 (ok). None of the bytes or ring slots may be lost!
            struct SplitEstaleRing {
                inner: SimulatedRing,
                phase: usize,
                held_sqe: Option<IoUringSqe>,
            }
            delegate_ring_storage!(
                SplitEstaleRing,
                inner,
                |self, to_submit, min_complete, flags| {
                    if self.phase == 0 {
                        self.phase = 1;
                        assert_eq!(to_submit, 3);
                        let mut head = *self.inner.sq_head;
                        let mut sqes = Vec::new();
                        for _ in 0..3 {
                            let arr_idx = (head & self.inner.sq_mask) as usize;
                            let sqe_idx =
                                (self.inner.sq_array[arr_idx] & self.inner.sq_mask) as usize;
                            sqes.push(self.inner.sqes[sqe_idx]);
                            head = head.wrapping_add(1);
                        }
                        *self.inner.sq_head = head;

                        let sqe0 = sqes[0];
                        let cqe0 = self.inner.fulfill_sqe(&sqe0);
                        self.inner.push_cqe(cqe0);
                        // Fail SQE 1 with ESTALE.
                        self.inner.push_cqe(IoUringCqe {
                            user_data: sqes[1].user_data,
                            res: -libc::ESTALE,
                            flags: 0,
                        });
                        // Hold SQE 2 in-flight for the drain enter call.
                        self.held_sqe = Some(sqes[2]);
                        return Ok(3);
                    }
                    if let Some(sqe2) = self.held_sqe.take() {
                        let cqe2 = self.inner.fulfill_sqe(&sqe2);
                        self.inner.push_cqe(cqe2);
                        return Ok(0);
                    }
                    self.inner.enter(to_submit, min_complete, flags)
                }
            );

            let file = reader.file();
            let cfg = IoUringPrefetchConfig {
                queue_depth: 4,
                max_batch_size: 4,
                ..IoUringPrefetchConfig::default()
            };
            let prefetcher =
                IoUringPrefetcher::init_with_backend(StorageMedium::SolidState, cfg, |entries| {
                    Ok(Box::new(SplitEstaleRing {
                        inner: SimulatedRing::new(Arc::clone(&file), entries),
                        phase: 0,
                        held_sqe: None,
                    }))
                })
                .unwrap();

            let mut b0 = vec![0u8; 64];
            let mut b1 = vec![0u8; 64];
            let mut b2 = vec![0u8; 64];
            let reopen_calls = AtomicUsize::new(0);
            let outcome = prefetcher
                .read_ranges_with_policy(
                    || reader.file(),
                    || {
                        let n = reopen_calls.fetch_add(1, Ordering::SeqCst);
                        if n == 0 {
                            Err(GuardError::Io(io::Error::from_raw_os_error(libc::EAGAIN)))
                        } else {
                            Ok(())
                        }
                    },
                    &mut [
                        (0u64, b0.as_mut_slice()),
                        (256u64, b1.as_mut_slice()),
                        (512u64, b2.as_mut_slice()),
                    ],
                    IoRetryPolicy {
                        max_retries: 2,
                        initial_backoff: std::time::Duration::ZERO,
                        max_backoff: std::time::Duration::ZERO,
                        retry_estale: true,
                    },
                    Some(reader.snapshot_ref()),
                    false,
                    reader.path_display(),
                )
                .unwrap();

            assert_eq!(outcome.mode, IoUringDispatchMode::IoUring);
            assert_eq!(reopen_calls.load(Ordering::SeqCst), 2);
            assert_eq!(b0, data[0..64]);
            assert_eq!(b1, data[256..320]);
            assert_eq!(b2, data[512..576]);

            // Subsequent 4-range read still has all 4 ring slots available.
            let mut follow: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 32]).collect();
            let mut follow_ops: Vec<(u64, &mut [u8])> = follow
                .iter_mut()
                .enumerate()
                .map(|(i, buf)| (u64::try_from(i * 128).unwrap(), buf.as_mut_slice()))
                .collect();
            let follow_out = prefetcher
                .read_ranges_for_reader(&reader, &mut follow_ops)
                .unwrap();
            assert_eq!(follow_out.mode, IoUringDispatchMode::IoUring);
            for (i, buf) in follow.iter().enumerate() {
                assert_eq!(buf.as_slice(), &data[i * 128..i * 128 + 32]);
            }
        }

        #[test]
        fn panic_unwind_drains_ring_and_clears_dirty_ring_state() {
            let (_dir, path, data) = make_pattern_file(2048);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();
            let file = reader.file();

            struct EstaleTriggerRing(SimulatedRing);
            delegate_ring_storage!(
                EstaleTriggerRing,
                0,
                |self, to_submit, _min_complete, _flags| {
                    let mut head = *self.0.sq_head;
                    let tail = *self.0.sq_tail;
                    let mut consumed = 0u32;
                    while head != tail && consumed < to_submit {
                        let arr_idx = (head & self.0.sq_mask) as usize;
                        let sqe_idx = (self.0.sq_array[arr_idx] & self.0.sq_mask) as usize;
                        let sqe = self.0.sqes[sqe_idx];
                        self.0.push_cqe(IoUringCqe {
                            user_data: sqe.user_data,
                            res: -libc::ESTALE,
                            flags: 0,
                        });
                        head = head.wrapping_add(1);
                        consumed += 1;
                    }
                    *self.0.sq_head = head;
                    Ok(consumed)
                }
            );

            let prefetcher = IoUringPrefetcher::init_with_backend(
                StorageMedium::SolidState,
                IoUringPrefetchConfig::default(),
                |entries| {
                    Ok(Box::new(EstaleTriggerRing(SimulatedRing::new(
                        Arc::clone(&file),
                        entries,
                    ))))
                },
            )
            .unwrap();

            let mut buf = vec![0u8; 64];
            let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = prefetcher.read_ranges_with_policy(
                    || reader.file(),
                    || panic!("simulated panic during reopen"),
                    &mut [(0u64, buf.as_mut_slice())],
                    IoRetryPolicy {
                        max_retries: 1,
                        retry_estale: true,
                        ..IoRetryPolicy::default()
                    },
                    None,
                    false,
                    reader.path_display(),
                );
            }));
            assert!(panic_res.is_err());
            assert!(!prefetcher.is_io_uring_active());

            // Dirty ring was cleared on unwind, so subsequent reads safely fall back.
            let mut next_buf = vec![0u8; 64];
            let next_out = prefetcher
                .read_ranges_for_reader(&reader, &mut [(128u64, next_buf.as_mut_slice())])
                .unwrap();
            assert_eq!(
                next_out.mode,
                IoUringDispatchMode::PositionedReadFallback(IoUringFallbackReason::RuntimeError)
            );
            assert_eq!(next_buf, data[128..192]);
        }

        #[test]
        fn early_exit_with_multi_cqe_does_not_overwait_in_abort_drain() {
            let (_dir, path, data) = make_pattern_file(2048);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();
            let file = reader.file();

            // Case 1: 2 SQEs complete in one `enter`; CQE 0 fails with EOF while CQE 1
            // is also already reaped in `completed_batch`. InFlightGuard::drop must see
            // pending_cqes == 0 and NOT call enter(0, >0, IORING_ENTER_GETEVENTS).
            let mut eof_buf = vec![0u8; 64];
            let mut ok_buf = vec![0u8; 64];
            let enter_calls_eof = Arc::new(AtomicUsize::new(0));
            let enter_calls_eof_ref = Arc::clone(&enter_calls_eof);
            let eof_prefetcher = IoUringPrefetcher::init_with_backend(
                StorageMedium::SolidState,
                IoUringPrefetchConfig::default(),
                |entries| {
                    let mut sim = SimulatedRing::new(Arc::clone(&file), entries);
                    sim.reverse_cqes = false;
                    struct CountedRing {
                        inner: SimulatedRing,
                        calls: Arc<AtomicUsize>,
                    }
                    delegate_ring_storage!(
                        CountedRing,
                        inner,
                        |self, to_submit, min_complete, flags| {
                            self.calls.fetch_add(1, Ordering::SeqCst);
                            self.inner.enter(to_submit, min_complete, flags)
                        }
                    );
                    Ok(Box::new(CountedRing {
                        inner: sim,
                        calls: Arc::clone(&enter_calls_eof_ref),
                    }))
                },
            )
            .unwrap();
            let err = eof_prefetcher
                .read_ranges_for_reader(
                    &reader,
                    &mut [
                        (0u64, ok_buf.as_mut_slice()),
                        (4096u64, eof_buf.as_mut_slice()),
                    ],
                )
                .unwrap_err();
            assert!(matches!(
                err,
                GuardError::Io(ref e) if e.kind() == io::ErrorKind::UnexpectedEof
            ));
            // Only the initial submit enter ran; abort drain did not call enter again.
            assert_eq!(enter_calls_eof.load(Ordering::SeqCst), 1);

            // Case 2: 2 SQEs complete in one `enter`; CQE 0 returns -EINVAL (Fallback)
            // while CQE 1 is already in `completed_batch`. InFlightGuard::drop must not
            // over-wait, and the fallback finishes both segments cleanly.
            struct MultiCqeFallbackRing {
                inner: SimulatedRing,
                calls: Arc<AtomicUsize>,
            }
            delegate_ring_storage!(
                MultiCqeFallbackRing,
                inner,
                |self, to_submit, min_complete, flags| {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    assert!(
                        to_submit > 0,
                        "abort drain must not call enter with 0 to_submit"
                    );
                    let mut head = *self.inner.sq_head;
                    let tail = *self.inner.sq_tail;
                    let mut consumed = 0u32;
                    while head != tail && consumed < to_submit {
                        let arr_idx = (head & self.inner.sq_mask) as usize;
                        let sqe_idx = (self.inner.sq_array[arr_idx] & self.inner.sq_mask) as usize;
                        let sqe = self.inner.sqes[sqe_idx];
                        let cqe = if consumed == 0 {
                            IoUringCqe {
                                user_data: sqe.user_data,
                                res: -libc::EINVAL,
                                flags: 0,
                            }
                        } else {
                            self.inner.fulfill_sqe(&sqe)
                        };
                        self.inner.push_cqe(cqe);
                        head = head.wrapping_add(1);
                        consumed += 1;
                    }
                    *self.inner.sq_head = head;
                    let available_cqes = (*self.inner.cq_tail).wrapping_sub(*self.inner.cq_head);
                    if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete > available_cqes {
                        panic!("would deadlock: min_complete={min_complete} > available={available_cqes}");
                    }
                    Ok(consumed)
                }
            );
            let enter_calls_fb = Arc::new(AtomicUsize::new(0));
            let enter_calls_fb_ref = Arc::clone(&enter_calls_fb);
            let fb_prefetcher = IoUringPrefetcher::init_with_backend(
                StorageMedium::SolidState,
                IoUringPrefetchConfig::default(),
                |entries| {
                    Ok(Box::new(MultiCqeFallbackRing {
                        inner: SimulatedRing::new(Arc::clone(&file), entries),
                        calls: Arc::clone(&enter_calls_fb_ref),
                    }))
                },
            )
            .unwrap();
            let mut fb_a = vec![0u8; 64];
            let mut fb_b = vec![0u8; 64];
            let out = fb_prefetcher
                .read_ranges_for_reader(
                    &reader,
                    &mut [(0u64, fb_a.as_mut_slice()), (256u64, fb_b.as_mut_slice())],
                )
                .unwrap();
            assert_eq!(
                out.mode,
                IoUringDispatchMode::PositionedReadFallback(IoUringFallbackReason::RuntimeError)
            );
            assert_eq!(enter_calls_fb.load(Ordering::SeqCst), 1);
            assert_eq!(fb_a, data[0..64]);
            assert_eq!(fb_b, data[256..320]);
        }

        #[test]
        fn below_threshold_and_disabled_config_stay_on_positioned_reads() {
            let (_dir, path, data) = make_pattern_file(2048);
            let reader = PositionalReader::open(&path, FileOpenPolicy::default()).unwrap();
            let file = reader.file();

            let cfg = IoUringPrefetchConfig {
                min_batch_ranges: 3,
                ..IoUringPrefetchConfig::default()
            };
            let prefetcher =
                IoUringPrefetcher::init_with_backend(StorageMedium::SolidState, cfg, |entries| {
                    Ok(Box::new(SimulatedRing::new(Arc::clone(&file), entries)))
                })
                .unwrap();

            let mut a = vec![0u8; 64];
            let mut b = vec![0u8; 64];
            let outcome = prefetcher
                .read_ranges_for_reader(
                    &reader,
                    &mut [(0u64, a.as_mut_slice()), (512u64, b.as_mut_slice())],
                )
                .unwrap();
            assert_eq!(
                outcome.mode,
                IoUringDispatchMode::PositionedReadFallback(
                    IoUringFallbackReason::BelowBatchThreshold
                )
            );
            assert_eq!(a, data[0..64]);
            assert_eq!(b, data[512..576]);
        }
    }
}
