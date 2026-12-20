"""Thin lazy Python wrappers for file operations, rechunking, recovery, and I/O tracing."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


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
    """Context manager activating ``NETCDFRUST_LOG_LEVEL`` diagnostics and collecting reports."""
    from ._netcdfrust_rs import get_log_level, set_log_level

    prev = get_log_level()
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
        set_log_level(prev)
