"""Thin lazy Python wrappers for file operations, rechunking, recovery, and I/O tracing."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

_TRACE_LOCK = threading.Lock()
_TRACE_DEPTH = 0
_TRACE_SAVED_LEVEL: int | None = None


@dataclass
class TraceIoReport:
    """JSON- and Chrome-Trace-serializable report returned by :func:`trace_io`."""

    level: str = "summary"
    profiles: list[dict[str, Any]] = field(default_factory=list)

    def add_profile(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "profiles": [json.loads(p["json"]) if isinstance(p.get("json"), str) else p for p in self.profiles],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def to_chrome_trace_jsonl(self) -> str:
        return "".join(str(p.get("chrome_trace_jsonl", "")) for p in self.profiles)


@contextlib.contextmanager
def trace_io(level: str = "summary") -> Iterator[TraceIoReport]:
    """Context manager activating ``NETCDFRUST_LOG_LEVEL`` diagnostics with thread-safe refcounting."""
    from ._netcdfrust_rs import get_log_level, set_log_level

    global _TRACE_DEPTH, _TRACE_SAVED_LEVEL
    with _TRACE_LOCK:
        if _TRACE_DEPTH == 0:
            _TRACE_SAVED_LEVEL = get_log_level()
        _TRACE_DEPTH += 1
        env_raw = os.environ.get("NETCDFRUST_LOG_LEVEL")
        if env_raw is not None:
            set_log_level(env_raw)
        elif level in ("detailed", "trace"):
            set_log_level(5)
        elif level == "summary":
            set_log_level(3)
    report = TraceIoReport(level=level)
    try:
        yield report
    finally:
        with _TRACE_LOCK:
            _TRACE_DEPTH -= 1
            if _TRACE_DEPTH == 0 and _TRACE_SAVED_LEVEL is not None:
                set_log_level(_TRACE_SAVED_LEVEL)
                _TRACE_SAVED_LEVEL = None
