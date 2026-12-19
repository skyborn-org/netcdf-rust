//! Pure-Rust, zero-GIL progress reporting trait and atomic `< PIPE_BUF` stderr reporter.

use std::env;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::{PlannerError, Result};

const BAR_WIDTH: usize = 24;
const DEFAULT_THROTTLE: Duration = Duration::from_millis(100);
const DEFAULT_LINE_THROTTLE: Duration = Duration::from_secs(2);
const MAX_TARGET_NAME_CHARS: usize = 24;
const SAFE_ATOMIC_LINE_BYTES: usize = 512;

static ACTIVE_PROGRESS_BARS: AtomicUsize = AtomicUsize::new(0);

const WORKER_RANK_ENV_VARS: [&str; 13] = [
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "PMIX_RANK",
    "MV2_COMM_WORLD_RANK",
    "RANK",
    "LOCAL_RANK",
    "PBS_TASKNUM",
    "SLURM_ARRAY_TASK_ID",
    "PBS_ARRAY_INDEX",
    "PBS_ARRAYID",
    "PARALLEL_SEQ",
    "DASK_WORKER_NAME",
];

/// Requested rendering mode for [`StderrProgressReporter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    #[default]
    Auto,
    Tty,
    Line,
    Off,
}

impl ProgressMode {
    /// Parse a mode name (`"auto"`, `"tty"`, `"line"`, or `"off"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "tty" => Ok(Self::Tty),
            "line" => Ok(Self::Line),
            "off" => Ok(Self::Off),
            _ => Err(PlannerError::InvalidArgument(format!(
                "invalid progress mode {raw:?}; expected 'auto', 'tty', 'line', or 'off'"
            ))),
        }
    }
}

/// Resolved effective rendering mode after TTY/distributed/env detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveMode {
    Off,
    Tty,
    Line,
}

/// Progress snapshot reported at chunk, slab, or wavefront boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressSnapshot {
    pub items_done: usize,
    pub items_total: Option<usize>,
    pub raw_bytes: u64,
    pub encoded_bytes: u64,
    pub elapsed_s: f64,
    pub done: bool,
}

/// Generic progress callback interface implemented by stderr, test, or UI reporters.
pub trait ProgressReporter {
    /// Emit an intermediate progress update (implementations may throttle).
    fn report(&mut self, snapshot: &ProgressSnapshot);

    /// Emit the final completion update and flush any open TTY line.
    fn finish(&mut self, snapshot: &ProgressSnapshot);

    /// Return `false` when reporting is disabled so callers can skip snapshot work.
    #[inline]
    fn is_enabled(&self) -> bool {
        true
    }
}

/// Zero-overhead reporter that discards all progress updates.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopProgressReporter;

impl ProgressReporter for NoopProgressReporter {
    #[inline]
    fn report(&mut self, _snapshot: &ProgressSnapshot) {}

    #[inline]
    fn finish(&mut self, _snapshot: &ProgressSnapshot) {}

    #[inline]
    fn is_enabled(&self) -> bool {
        false
    }
}

/// Parse `NETCDFRUST_PROGRESS` environment override.
pub fn parse_env_progress_mode() -> Option<ProgressMode> {
    let val = env::var("NETCDFRUST_PROGRESS").ok()?;
    let norm = val.trim().to_ascii_lowercase();
    match norm.as_str() {
        "" => None,
        "auto" | "1" | "true" | "yes" => Some(ProgressMode::Auto),
        "tty" => Some(ProgressMode::Tty),
        "line" => Some(ProgressMode::Line),
        "off" | "0" | "false" | "no" | "none" => Some(ProgressMode::Off),
        _ => None,
    }
}

fn detect_worker_context() -> (Option<String>, bool) {
    let rank = WORKER_RANK_ENV_VARS.iter().find_map(|var| {
        env::var(var)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    });
    let dumb = env::var("TERM")
        .ok()
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("dumb"));
    (rank, dumb)
}

/// Compact a file path or basename to at most 24 characters (`...tail.nc`).
pub fn compact_target_name(name: &str) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let base = Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    let chars: Vec<char> = base.chars().collect();
    if chars.len() <= MAX_TARGET_NAME_CHARS {
        Some(base.to_string())
    } else {
        let keep = MAX_TARGET_NAME_CHARS.saturating_sub(3);
        let tail: String = chars[chars.len() - keep..].iter().collect();
        Some(format!("...{tail}"))
    }
}

/// Detect whether the active locale supports UTF-8 block drawing characters.
pub fn detect_unicode_locale() -> bool {
    for var in ["LC_ALL", "LC_CTYPE", "LANG"] {
        if let Some(val) = env::var_os(var) {
            if !val.is_empty() {
                let s = val.to_string_lossy();
                return s.contains("utf") || s.contains("UTF");
            }
        }
    }
    #[cfg(windows)]
    if env::var_os("WT_SESSION").is_some() {
        return true;
    }
    false
}

/// Format an integer byte count into compact IEC units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_iec_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Format seconds into compact duration (`MM:SS`, `HH:MM:SS`, `Xh XXm`, or `Xd XXh`).
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "00:00".to_string();
    }
    let total_s = secs.round() as u64;
    let days = total_s / 86_400;
    let hours = (total_s % 86_400) / 3_600;
    let mins = (total_s % 3_600) / 60;
    let s = total_s % 60;
    if days > 0 {
        format!("{days}d {hours:02}h")
    } else if total_s >= 36_000 {
        format!("{hours}h {mins:02}m")
    } else if hours > 0 {
        format!("{hours:02}:{mins:02}:{s:02}")
    } else {
        format!("{mins:02}:{s:02}")
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Atomic `< PIPE_BUF` stderr progress reporter honoring `NETCDFRUST_PROGRESS`,
/// `NO_COLOR`, distributed rank detection, and concurrent active-bar downgrade.
pub struct StderrProgressReporter {
    label: &'static str,
    codec_name: &'static str,
    total_items: Option<usize>,
    target_name: Option<String>,
    effective_mode: EffectiveMode,
    tracks_global: bool,
    released_global: bool,
    rank: Option<String>,
    start: Instant,
    last_draw: Option<Instant>,
    last_bucket: u8,
    throttle: Duration,
    line_throttle: Duration,
    use_color: bool,
    use_unicode: bool,
    tty_line_open: bool,
    finished: bool,
}

impl StderrProgressReporter {
    /// Construct a stderr progress reporter using environment-detected settings.
    pub fn for_stderr(
        label: &'static str,
        codec_name: &'static str,
        total_items: Option<usize>,
        target_name: Option<&str>,
        requested_mode: ProgressMode,
        is_child_worker: bool,
    ) -> Self {
        let compact_target = target_name.and_then(compact_target_name);
        let env_override = parse_env_progress_mode();
        if requested_mode == ProgressMode::Off || env_override == Some(ProgressMode::Off) {
            return Self::disabled(label, codec_name, total_items, compact_target);
        }

        let mode_choice = match env_override {
            Some(ProgressMode::Tty) => ProgressMode::Tty,
            Some(ProgressMode::Line) => ProgressMode::Line,
            Some(ProgressMode::Auto | ProgressMode::Off) | None => requested_mode,
        };
        let active_count = ACTIVE_PROGRESS_BARS.fetch_add(1, Ordering::Relaxed) + 1;
        let is_tty = io::stderr().is_terminal();
        let use_color = is_tty && env::var_os("NO_COLOR").is_none();
        let use_unicode = detect_unicode_locale();
        let (rank, term_is_dumb) = detect_worker_context();

        let effective_mode = match mode_choice {
            ProgressMode::Off => EffectiveMode::Off,
            ProgressMode::Tty => EffectiveMode::Tty,
            ProgressMode::Line => EffectiveMode::Line,
            ProgressMode::Auto => {
                if !is_tty || is_child_worker || rank.is_some() || term_is_dumb || active_count > 1
                {
                    EffectiveMode::Line
                } else {
                    EffectiveMode::Tty
                }
            }
        };

        Self {
            label,
            codec_name,
            total_items,
            target_name: compact_target,
            effective_mode,
            tracks_global: true,
            released_global: false,
            rank,
            start: Instant::now(),
            last_draw: None,
            last_bucket: 0,
            throttle: DEFAULT_THROTTLE,
            line_throttle: DEFAULT_LINE_THROTTLE,
            use_color,
            use_unicode,
            tty_line_open: false,
            finished: effective_mode == EffectiveMode::Off,
        }
    }

    fn disabled(
        label: &'static str,
        codec_name: &'static str,
        total_items: Option<usize>,
        target_name: Option<String>,
    ) -> Self {
        Self {
            label,
            codec_name,
            total_items,
            target_name,
            effective_mode: EffectiveMode::Off,
            tracks_global: false,
            released_global: true,
            rank: None,
            start: Instant::now(),
            last_draw: None,
            last_bucket: 0,
            throttle: DEFAULT_THROTTLE,
            line_throttle: DEFAULT_LINE_THROTTLE,
            use_color: false,
            use_unicode: false,
            tty_line_open: false,
            finished: true,
        }
    }

    /// Construct a deterministic reporter with explicit rendering options (no global tracking).
    pub fn with_mode_options(
        label: &'static str,
        codec_name: &'static str,
        total_items: Option<usize>,
        effective_mode: EffectiveMode,
        rank: Option<String>,
        target_name: Option<&str>,
        use_color: bool,
        use_unicode: bool,
    ) -> Self {
        Self {
            label,
            codec_name,
            total_items,
            target_name: target_name.and_then(compact_target_name),
            effective_mode,
            tracks_global: false,
            released_global: true,
            rank,
            start: Instant::now(),
            last_draw: None,
            last_bucket: 0,
            throttle: DEFAULT_THROTTLE,
            line_throttle: DEFAULT_LINE_THROTTLE,
            use_color,
            use_unicode,
            tty_line_open: false,
            finished: effective_mode == EffectiveMode::Off,
        }
    }

    /// Active resolved mode (`Off`, `Tty`, or `Line`).
    #[inline]
    pub fn effective_mode(&self) -> EffectiveMode {
        self.effective_mode
    }

    /// Elapsed seconds since reporter creation.
    #[inline]
    pub fn elapsed_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn release_global(&mut self) {
        if self.tracks_global && !self.released_global {
            self.released_global = true;
            let mut cur = ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed);
            while cur > 0 {
                match ACTIVE_PROGRESS_BARS.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(next) => cur = next,
                }
            }
        }
    }

    /// Format a single compact status line strictly under POSIX `PIPE_BUF` (512 bytes).
    pub fn format_line(&self, snap: &ProgressSnapshot) -> String {
        let mut out = String::with_capacity(144);
        if let Some(ref r) = self.rank {
            let _ = write!(out, "[rank {r}] ");
        }
        let _ = write!(out, "{:<5} ", self.label);
        if let Some(ref target) = self.target_name {
            let _ = write!(out, "{target} ");
        }

        let (filled, total_opt) = match snap.items_total.or(self.total_items) {
            Some(total) => {
                let frac = if total == 0 {
                    if snap.done {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (snap.items_done as f64 / total as f64).clamp(0.0, 1.0)
                };
                (
                    ((frac * BAR_WIDTH as f64).round() as usize).min(BAR_WIDTH),
                    Some((total, frac * 100.0)),
                )
            }
            None => (BAR_WIDTH, None),
        };

        let (fill_ch, empty_ch) = if self.use_unicode {
            ('\u{2588}', '\u{2591}')
        } else {
            ('#', '-')
        };
        if self.use_color {
            out.push_str("\x1b[96m[");
        } else {
            out.push('[');
        }
        for _ in 0..filled {
            out.push(fill_ch);
        }
        for _ in filled..BAR_WIDTH {
            out.push(empty_ch);
        }
        out.push_str(if self.use_color { "]\x1b[0m " } else { "] " });

        match total_opt {
            Some((total, pct)) => {
                let _ = write!(out, "{}/{total} ({pct:.1}%) | ", snap.items_done);
            }
            None => {
                let _ = write!(out, "{} | ", snap.items_done);
            }
        }
        out.push_str("raw ");
        out.push_str(&format_iec_bytes(snap.raw_bytes));
        if self.codec_name != "none" && snap.encoded_bytes > 0 {
            let ratio = snap.raw_bytes as f64 / snap.encoded_bytes as f64;
            let _ = write!(
                out,
                " -> {} {} ({ratio:.2}x)",
                self.codec_name,
                format_iec_bytes(snap.encoded_bytes)
            );
        }
        let rate_mib = if snap.elapsed_s > 0.0 {
            (snap.raw_bytes as f64 / (1024.0 * 1024.0)) / snap.elapsed_s
        } else {
            0.0
        };
        let _ = write!(
            out,
            " | {rate_mib:.1} MiB/s | {}",
            if snap.done {
                "done".to_string()
            } else {
                format_duration(snap.elapsed_s)
            }
        );

        let max_body = SAFE_ATOMIC_LINE_BYTES.saturating_sub(8);
        if out.len() > max_body {
            out.truncate(truncate_utf8_bytes(&out, max_body).len());
        }
        out
    }

    fn emit_line(&mut self, snap: &ProgressSnapshot) {
        let line = self.format_line(snap);
        let mut frame = String::with_capacity(line.len() + 6);
        match self.effective_mode {
            EffectiveMode::Off => return,
            EffectiveMode::Tty => {
                frame.push('\r');
                frame.push_str(&line);
                if snap.done {
                    frame.push('\n');
                    self.tty_line_open = false;
                } else {
                    frame.push_str("\x1b[K");
                    self.tty_line_open = true;
                }
            }
            EffectiveMode::Line => {
                frame.push_str(&line);
                frame.push('\n');
            }
        }
        let truncated = if frame.len() > SAFE_ATOMIC_LINE_BYTES {
            let mut body = truncate_utf8_bytes(&frame, SAFE_ATOMIC_LINE_BYTES - 1).to_string();
            body.push('\n');
            body
        } else {
            frame
        };
        let stderr = io::stderr();
        let mut handle = stderr.lock();
        let _ = handle.write_all(truncated.as_bytes());
        let _ = handle.flush();
    }

    fn should_emit_update(&mut self, snap: &ProgressSnapshot, now: Instant) -> bool {
        if snap.done {
            return true;
        }
        match self.effective_mode {
            EffectiveMode::Off => false,
            EffectiveMode::Tty => self
                .last_draw
                .is_none_or(|prev| now.duration_since(prev) >= self.throttle),
            EffectiveMode::Line => {
                let bucket = snap.items_total.or(self.total_items).map_or(0, |total| {
                    if total == 0 {
                        0
                    } else {
                        ((snap.items_done.saturating_mul(4)) / total).min(4) as u8
                    }
                });
                let new_bucket = bucket > self.last_bucket;
                let timer_due = self
                    .last_draw
                    .is_none_or(|prev| now.duration_since(prev) >= self.line_throttle);
                if new_bucket {
                    self.last_bucket = bucket;
                }
                new_bucket || timer_due
            }
        }
    }
}

impl ProgressReporter for StderrProgressReporter {
    fn report(&mut self, snapshot: &ProgressSnapshot) {
        if self.finished || self.effective_mode == EffectiveMode::Off {
            return;
        }
        let now = Instant::now();
        if !self.should_emit_update(snapshot, now) {
            return;
        }
        self.last_draw = Some(now);
        self.emit_line(snapshot);
        if snapshot.done {
            self.finished = true;
            self.release_global();
        }
    }

    fn finish(&mut self, snapshot: &ProgressSnapshot) {
        if self.finished || self.effective_mode == EffectiveMode::Off {
            return;
        }
        let mut final_snap = *snapshot;
        final_snap.done = true;
        self.emit_line(&final_snap);
        self.finished = true;
        self.release_global();
    }

    #[inline]
    fn is_enabled(&self) -> bool {
        self.effective_mode != EffectiveMode::Off
    }
}

impl Drop for StderrProgressReporter {
    fn drop(&mut self) {
        if self.tty_line_open {
            let _ = io::stderr().write_all(b"\n");
            self.tty_line_open = false;
        }
        self.release_global();
    }
}
