"""Unified three-layer execution runtime (``PlannedSession``).

This module uses only the Python standard library (plus lazy imports of the
native extension and reader/xarray facades) so importing it never triggers
eager NumPy, xarray, dask, or pandas imports.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import contextvars
import os
import sys
from typing import Any

from .budget import (
    AutoStreamLiteral,
    PlannerPolicy,
    ResourceBudget,
    active_auto_stream,
    get_active_resource_budget,
    parse_memory_size_bytes,
    resource_budget,
)

_ACTIVE_SESSION: contextvars.ContextVar[PlannedSession | None] = contextvars.ContextVar(
    "netcdfrust_active_planned_session", default=None
)


def get_active_session() -> PlannedSession | None:
    """Return the currently active :class:`PlannedSession`, or ``None``."""
    return _ACTIVE_SESSION.get()


def probe_rlimit_nofile() -> int | None:
    """Return the calling process's soft ``RLIMIT_NOFILE`` descriptor cap, if finite."""
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY and soft > 0:
            return int(soft)
    except (ImportError, OSError, ValueError):
        pass
    return None


def _detect_explicit_outer_dask_workers() -> int | None:
    """Detect explicitly configured Dask worker/thread concurrency without importing ``dask``."""
    for mod_name in ("distributed", "dask.distributed"):
        dist_mod = sys.modules.get(mod_name)
        if dist_mod is None:
            continue
        get_client = getattr(dist_mod, "get_client", None)
        if not callable(get_client):
            continue
        try:
            client = get_client()
            nthreads = client.nthreads()
            if isinstance(nthreads, Mapping) and nthreads:
                total = sum(int(v) for v in nthreads.values() if isinstance(v, int) and v > 0)
                if total > 0:
                    return total
        except Exception:
            pass

    dask_mod = sys.modules.get("dask")
    if dask_mod is not None:
        config_mod = getattr(dask_mod, "config", None)
        getter = getattr(config_mod, "get", None)
        if callable(getter):
            try:
                configured = getter("num_workers", None)
                if isinstance(configured, int) and not isinstance(configured, bool) and configured > 0:
                    return configured
            except Exception:
                pass

    env_val = os.environ.get("DASK_NUM_WORKERS")
    if env_val is not None:
        trimmed = env_val.strip()
        if trimmed.isdigit():
            parsed = int(trimmed)
            if parsed > 0:
                return parsed
    return None


def detect_outer_dask_workers() -> int:
    """Detect active Dask worker/thread concurrency without importing ``dask``."""
    detected = _detect_explicit_outer_dask_workers()
    return detected if detected is not None else 1


class PlannedSession:
    """Unified runtime session binding one :class:`ResourceBudget` across readers,
    streaming writers, ``open_mfdataset`` / ``MfNcStore``, and adaptive telemetry.
    """

    def __init__(
        self,
        budget_or_plan: ResourceBudget | Mapping[str, Any] | Any | None = None,
        *,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        threads_per_worker: int | None = None,
        num_workers: int | None = None,
        auto_stream: AutoStreamLiteral | bool | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        clamp_low_ram: bool | None = None,
        prefer_physical_cores: bool | None = None,
        prefetch_buffers: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        cooperative_ledger: bool | str | os.PathLike[str] | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
        available_bytes_override: int | None = None,
        total_bytes_override: int | None = None,
        process_rss_bytes_override: int | None = None,
        alloc_cpus_override: int | None = None,
        physical_cpus_override: int | None = None,
    ) -> None:
        from ._netcdfrust_rs import PlannedSession as _RsPlannedSession

        scope = resource_budget(
            budget_or_plan,
            max_mem=max_mem,
            num_threads=num_threads,
            threads_per_worker=threads_per_worker,
            auto_stream=auto_stream,
            num_workers=num_workers,
            shared_mmap_bytes=shared_mmap_bytes,
            extra_private_bytes=extra_private_bytes,
            clamp_low_ram=clamp_low_ram,
            prefer_physical_cores=prefer_physical_cores,
            prefetch_buffers=prefetch_buffers,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            cooperative_ledger=cooperative_ledger,
            policy=policy,
        )
        self.budget: ResourceBudget = scope.budget
        ledger_dir: str | None = None
        if isinstance(self.budget.cooperative_ledger, (str, os.PathLike)):
            ledger_dir = os.fspath(self.budget.cooperative_ledger)

        policy_dict = self.budget.policy.to_dict() if self.budget.policy is not None else None
        self._raw = _RsPlannedSession(
            max_mem_bytes=self.budget.max_mem,
            num_threads=self.budget.num_threads,
            num_workers=self.budget.num_workers,
            auto_stream=active_auto_stream(self.budget.auto_stream),
            shared_mmap_bytes=self.budget.shared_mmap_bytes or 0,
            extra_private_bytes=self.budget.extra_private_bytes or 0,
            clamp_low_ram=bool(self.budget.clamp_low_ram),
            prefer_physical_cores=bool(self.budget.prefer_physical_cores),
            prefetch_buffers=self.budget.prefetch_buffers or 1,
            io_concurrency=self.budget.io_concurrency,
            io_prefetch_bytes=self.budget.io_prefetch_bytes,
            ledger_dir=ledger_dir,
            policy=policy_dict,
            available_bytes_override=available_bytes_override,
            total_bytes_override=total_bytes_override,
            process_rss_bytes_override=process_rss_bytes_override,
            alloc_cpus_override=alloc_cpus_override,
            physical_cpus_override=physical_cpus_override,
        )
        self._ctx_stack: contextvars.ContextVar[
            tuple[tuple[resource_budget, contextvars.Token[PlannedSession | None]], ...]
        ] = contextvars.ContextVar(f"netcdfrust_session_ctx_stack_{id(self)}", default=())

    @property
    def raw(self) -> Any:
        """Underlying native ``_netcdfrust_rs.PlannedSession`` handle."""
        return self._raw

    @property
    def budget_cpus(self) -> int:
        return int(self._raw.budget_cpus)

    @property
    def budget_bytes(self) -> int:
        return int(self._raw.budget_bytes)

    @property
    def max_mem_bytes(self) -> int | None:
        return self._raw.max_mem_bytes

    @property
    def num_threads(self) -> int | None:
        return self._raw.num_threads

    @property
    def num_workers(self) -> int | None:
        return self._raw.num_workers

    @property
    def auto_stream(self) -> str:
        return str(self._raw.auto_stream)

    @property
    def io_concurrency(self) -> int | None:
        return self._raw.io_concurrency

    @property
    def io_prefetch_bytes(self) -> int | None:
        return self._raw.io_prefetch_bytes

    def __enter__(self) -> PlannedSession:
        budget_ctx = resource_budget(self.budget)
        budget_ctx.__enter__()
        try:
            session_token = _ACTIVE_SESSION.set(self)
        except Exception:
            budget_ctx.__exit__(None, None, None)
            raise
        self._ctx_stack.set((*self._ctx_stack.get(), (budget_ctx, session_token)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        stack = self._ctx_stack.get()
        if not stack:
            return
        budget_ctx, session_token = stack[-1]
        self._ctx_stack.set(stack[:-1])
        try:
            _ACTIVE_SESSION.reset(session_token)
        finally:
            budget_ctx.__exit__(exc_type, exc, tb)

    def open_limits(
        self,
        *,
        default_read_cap: int = (1 << 64) - 1,
        default_chunk_cap: int = 256 * 1024 * 1024,
        default_header_cap: int = 64 * 1024 * 1024,
    ) -> dict[str, int]:
        return dict(
            self._raw.open_limits(
                default_read_cap=default_read_cap,
                default_chunk_cap=default_chunk_cap,
                default_header_cap=default_header_cap,
            )
        )

    def plan_worker_pool(
        self,
        *,
        task_count: int | None = None,
        per_worker_base_bytes: int = 0,
        per_task_bytes: int = 0,
        min_worker_budget_bytes: int | None = None,
        max_workers: int | None = None,
        threads_per_worker: int | None = None,
    ) -> dict[str, Any]:
        return dict(
            self._raw.plan_worker_pool(
                task_count=task_count,
                per_worker_base_bytes=per_worker_base_bytes,
                per_task_bytes=per_task_bytes,
                min_worker_budget_bytes=min_worker_budget_bytes,
                max_workers=max_workers,
                threads_per_worker=threads_per_worker,
            )
        )

    def plan_streaming_rechunk(
        self,
        shape: list[int] | tuple[int, ...],
        itemsize: int,
        *,
        source_chunks: list[int] | tuple[int, ...] | None = None,
        target_chunks: list[int] | tuple[int, ...] | None = None,
        concurrent_vars: int = 1,
        unlimited_axis: int | None = None,
        explicit_window: list[int] | tuple[int, ...] | None = None,
        auto_stream: AutoStreamLiteral | bool | None = None,
    ) -> dict[str, Any]:
        auto_str: str | None
        if auto_stream is None:
            auto_str = None
        elif isinstance(auto_stream, bool):
            auto_str = "always" if auto_stream else "never"
        else:
            auto_str = auto_stream
        return dict(
            self._raw.plan_streaming_rechunk(
                list(shape),
                itemsize,
                source_chunks=list(source_chunks) if source_chunks is not None else None,
                target_chunks=list(target_chunks) if target_chunks is not None else None,
                concurrent_vars=concurrent_vars,
                unlimited_axis=unlimited_axis,
                explicit_window=list(explicit_window) if explicit_window is not None else None,
                auto_stream=auto_str,
            )
        )

    def plan_multifile(
        self,
        file_count: int,
        *,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        max_open_files: int | None = None,
        rlimit_nofile: int | None = None,
        outer_workers: int | None = None,
        scan_io_cap: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        storage_medium: str | None = None,
    ) -> dict[str, Any]:
        eff_rlimit = rlimit_nofile if rlimit_nofile is not None else probe_rlimit_nofile()
        eff_outer = outer_workers if outer_workers is not None else _detect_explicit_outer_dask_workers()
        eff_prefetch = (
            parse_memory_size_bytes(io_prefetch_bytes, name="io_prefetch_bytes")
            if io_prefetch_bytes is not None
            else None
        )
        return dict(
            self._raw.plan_multifile(
                file_count,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                max_open_files=max_open_files,
                rlimit_nofile=eff_rlimit,
                outer_workers=eff_outer,
                scan_io_cap=scan_io_cap,
                io_concurrency=io_concurrency,
                io_prefetch_bytes=eff_prefetch,
                storage_medium=storage_medium,
            )
        )

    def plan_mf_chunks(
        self,
        virtual_shape: list[int] | tuple[int, ...],
        base_chunks: list[int] | tuple[int, ...],
        itemsize: int,
        concat_axis: int,
        *,
        max_chunk_bytes: int | float | str | None = None,
    ) -> tuple[int, ...]:
        parsed_cap = (
            parse_memory_size_bytes(max_chunk_bytes, name="target_chunk_bytes")
            if max_chunk_bytes is not None
            else None
        )
        out = self._raw.plan_mf_chunks(
            [int(d) for d in virtual_shape],
            [int(c) for c in base_chunks],
            int(itemsize),
            int(concat_axis),
            max_chunk_bytes=parsed_cap,
        )
        return tuple(int(c) for c in out)

    def bounded_write_batch_bytes(self) -> int:
        return int(self._raw.bounded_write_batch_bytes())

    def bounded_write_batch_chunks(self, chunk_bytes: int) -> int:
        return int(self._raw.bounded_write_batch_chunks(chunk_bytes))

    def acquire_lease(
        self,
        reserved_bytes: int,
        *,
        reserved_cpus: int = 1,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> str:
        resolved = os.fspath(ledger_dir) if ledger_dir is not None else None
        return str(
            self._raw.acquire_lease(
                reserved_bytes,
                reserved_cpus=reserved_cpus,
                ledger_dir=resolved,
            )
        )

    def release_lease(self) -> None:
        self._raw.release_lease()

    def refresh_state(self) -> None:
        self._raw.refresh_state()

    def telemetry(self) -> dict[str, Any]:
        return dict(self._raw.telemetry())

    def open(self, filename_or_obj: Any, **kwargs: Any) -> Any:
        from .dataset import open as open_nc

        with self:
            return open_nc(filename_or_obj, **kwargs)

    def open_dataset(self, filename_or_obj: Any, **kwargs: Any) -> Any:
        from .dataset import open_dataset as open_xr

        with self:
            return open_xr(filename_or_obj, **kwargs)

    def open_mfdataset(
        self,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        **kwargs: Any,
    ) -> Any:
        from .xarray_plugin import open_mfdataset as open_mf

        kwargs.setdefault("session", self)
        with self:
            return open_mf(paths, **kwargs)


def planned_session(
    budget_or_plan: ResourceBudget | Mapping[str, Any] | Any | None = None,
    **kwargs: Any,
) -> PlannedSession:
    """Create a nestable :class:`PlannedSession` context manager."""
    if budget_or_plan is None and not kwargs:
        budget_or_plan = get_active_resource_budget()
    return PlannedSession(budget_or_plan, **kwargs)


__all__ = [
    "PlannedSession",
    "detect_outer_dask_workers",
    "get_active_session",
    "planned_session",
    "probe_rlimit_nofile",
]
