import os
from collections.abc import Mapping
from typing import Any

__version__: str

class NcFileHandle:
    @staticmethod
    def open(
        path: str,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
    ) -> NcFileHandle: ...
    @staticmethod
    def from_bytes(
        data: bytes,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
    ) -> NcFileHandle: ...
    @property
    def format(self) -> str: ...
    @property
    def max_read_bytes(self) -> int | None: ...
    @property
    def num_threads(self) -> int | None: ...
    def group_metadata(
        self,
        group_path: str | None = None,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[tuple[str, list[str], list[int], str, dict[str, Any], list[int] | None]],
        dict[str, Any],
        list[str],
    ]: ...
    def read_variable(
        self,
        name: str,
        group_path: str | None = None,
    ) -> Any: ...
    def read_slice(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        group_path: str | None = None,
    ) -> Any: ...

def probe_system_memory() -> dict[str, Any]: ...
def probe_system_topology() -> dict[str, Any]: ...
def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    prefetch_buffers: int = 1,
    prefer_physical_cores: bool = False,
    clamp_low_ram: bool = False,
    max_mem_bytes: int | None = None,
    ledger_dir: str | os.PathLike[str] | None = None,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def set_scoped_threads(n: int | None = None) -> int | None: ...
def current_scoped_threads() -> int | None: ...
def active_rayon_threads() -> int: ...
def consolidate_chunks(
    shape: list[int],
    base_chunks: list[int],
    itemsize: int,
    max_bytes: int,
    axis_priority: list[int] | None = None,
    fixed_axes: list[bool] | None = None,
) -> list[int]: ...
def plan_streaming_rechunk(
    shape: list[int],
    itemsize: int,
    source_chunks: list[int] | None = None,
    target_chunks: list[int] | None = None,
    concurrent_vars: int = 1,
    unlimited_axis: int | None = None,
    explicit_window: list[int] | None = None,
    max_mem_bytes: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    prefetch_buffers: int = 1,
    num_workers: int | None = None,
    threads_per_worker: int | None = None,
    auto_stream: str = "auto",
    ledger_dir: str | os.PathLike[str] | None = None,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def clamp_open_limits(
    available_bytes: int,
    explicit_max_mem: int | None = None,
    default_read_cap: int = ...,
    default_chunk_cap: int = 268435456,
    default_header_cap: int = 67108864,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, int]: ...
def adjust_batch_window(
    current_batch: list[int],
    align_chunks: list[int],
    domain_shape: list[int],
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    estimated_working_set_bytes: int,
    pareto_cap_bytes: int | None = None,
    allow_coalesce: bool = True,
    num_workers: int = 1,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def adjust_vertical_chunk_levels(
    current_window: int,
    total_extent: int,
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    per_slice_bytes: int,
    storage_chunk: int | None = None,
    prefetch_buffers: int = 1,
    allow_grow: bool = True,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def read_cooperative_ledger(
    ledger_dir: str | os.PathLike[str] | None = None,
    exclude_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]: ...

class LiveRssGovernor:
    def __init__(
        self,
        shape: list[int],
        itemsize: int,
        align_chunks: list[int],
        source_chunks: list[int] | None = None,
        target_chunks: list[int] | None = None,
        max_mem_bytes: int | None = None,
        allow_coalesce: bool = True,
        num_workers: int | None = None,
        threads_per_worker: int | None = None,
        auto_stream: str = "auto",
        policy: Mapping[str, Any] | Any | None = None,
    ) -> None: ...
    @staticmethod
    def from_plan(
        plan: dict[str, Any],
        align_chunks: list[int],
        domain_shape: list[int],
        allow_coalesce: bool = True,
        policy: Mapping[str, Any] | Any | None = None,
    ) -> LiveRssGovernor: ...
    def observe_and_adjust(
        self,
        current_batch: list[int],
        current_rss_bytes: int,
        available_bytes: int,
        estimated_working_set_bytes: int,
    ) -> dict[str, Any]: ...
    def step_live(
        self,
        current_batch: list[int],
        estimated_working_set_bytes: int,
    ) -> dict[str, Any]: ...

class CooperativeHostLease:
    def __init__(
        self,
        reserved_bytes: int,
        reserved_cpus: int = 1,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> None: ...
    @property
    def path(self) -> str: ...
    @property
    def reserved_bytes(self) -> int: ...
    @property
    def reserved_cpus(self) -> int: ...
    @property
    def pid(self) -> int: ...
    @property
    def is_active(self) -> bool: ...
    def release(self) -> None: ...
    def __enter__(self) -> CooperativeHostLease: ...
    def __exit__(
        self,
        exc_type: Any = None,
        exc: Any = None,
        tb: Any = None,
    ) -> bool: ...

class ProgressReporter:
    def __init__(
        self,
        label: str = "read",
        codec_name: str = "none",
        total_items: int | None = None,
        target_name: str | None = None,
        mode: str = "auto",
        is_child_worker: bool = False,
    ) -> None: ...
    @property
    def effective_mode(self) -> str: ...
    @property
    def is_enabled(self) -> bool: ...
    @property
    def elapsed_s(self) -> float: ...
    def report(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
        done: bool = False,
    ) -> None: ...
    def finish(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
    ) -> None: ...
    def format_line(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
        done: bool = False,
    ) -> str: ...
    def __enter__(self) -> ProgressReporter: ...
    def __exit__(
        self,
        exc_type: Any = None,
        exc: Any = None,
        tb: Any = None,
    ) -> bool: ...
