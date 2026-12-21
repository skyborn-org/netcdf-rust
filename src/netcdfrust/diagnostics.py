"""Runtime diagnostics for netcdf-rust without eagerly importing NumPy or xarray."""

from __future__ import annotations

from dataclasses import fields
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

from .budget import get_num_threads, get_resource_budget

_C_LIB_RE = re.compile(r"lib(netcdf|hdf5)", re.IGNORECASE)
_ENV_KEYS: tuple[str, ...] = (
    "NETCDFRUST_NUM_THREADS",
    "SKYBORN_NUM_THREADS",
    "NETCDFRUST_MAX_MEM_BYTES",
    "NETCDFRUST_AUTO_STREAM",
    "NETCDFRUST_LOG_LEVEL",
    "HDF5_USE_FILE_LOCKING",
)
_OPTIONAL_PACKAGES: tuple[str, ...] = (
    "numpy",
    "xarray",
    "dask",
    "pandas",
    "netCDF4",
    "h5netcdf",
    "h5py",
    "scipy",
    "pyarrow",
    "obstore",
    "fsspec",
    "virtualizarr",
)


def _line_links_c_lib(line: str) -> bool:
    tokens = line.split()
    if not tokens:
        return False
    # Inspect library basenames (first token and resolved target after "=>")
    # so directory names in the install path cannot trigger false positives.
    candidates = [tokens[0]]
    if len(tokens) >= 3 and tokens[1] == "=>":
        candidates.append(tokens[2])
    return any(_C_LIB_RE.search(os.path.basename(tok)) for tok in candidates)


def _probe_zero_c_linkage(ext_path: str | None) -> dict[str, Any]:
    if not ext_path or not os.path.isfile(ext_path):
        return {
            "extension_path": ext_path,
            "tool": None,
            "checked": False,
            "clean": None,
            "linked_c_libs": [],
        }

    system = platform.system()
    cmd: list[str] | None = None
    if system == "Linux" and shutil.which("ldd"):
        cmd = ["ldd", ext_path]
    elif system == "Darwin" and shutil.which("otool"):
        cmd = ["otool", "-L", ext_path]

    if cmd is None:
        return {
            "extension_path": ext_path,
            "tool": None,
            "checked": False,
            "clean": None,
            "linked_c_libs": [],
        }

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {
            "extension_path": ext_path,
            "tool": cmd[0],
            "checked": False,
            "clean": None,
            "linked_c_libs": [],
        }

    output = f"{proc.stdout}\n{proc.stderr}"
    linked = [line.strip() for line in output.splitlines() if _line_links_c_lib(line)]
    return {
        "extension_path": ext_path,
        "tool": cmd[0],
        "checked": proc.returncode == 0,
        "clean": len(linked) == 0 if proc.returncode == 0 else None,
        "linked_c_libs": linked,
    }


def _probe_xarray_backend() -> dict[str, Any]:
    installed = importlib.util.find_spec("xarray") is not None
    registered = False
    entry_value: str | None = None
    try:
        eps = importlib.metadata.entry_points(group="xarray.backends")
        for ep in eps:
            if ep.name == "netcdf-rust":
                registered = True
                entry_value = ep.value
                break
    except Exception:
        registered = False
    return {
        "installed": installed,
        "registered": registered,
        "entrypoint": entry_value,
    }


def _probe_optional_deps() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in _OPTIONAL_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _serialize_budget() -> dict[str, Any] | None:
    budget = get_resource_budget()
    if budget is None:
        return None
    out: dict[str, Any] = {}
    for f in fields(budget):
        val = getattr(budget, f.name)
        if val is None:
            out[f.name] = None
        elif f.name == "policy" and hasattr(val, "to_dict"):
            out[f.name] = val.to_dict()
        elif isinstance(val, os.PathLike):
            out[f.name] = os.fspath(val)
        else:
            out[f.name] = val
    return out


def doctor() -> dict[str, Any]:
    """Collect runtime diagnostics for ``netcdf-rust`` without importing heavy dependencies."""
    from . import _netcdfrust_rs as rs

    backend_meta = dict(rs.backend_info())
    caps = dict(rs.capabilities())
    version = str(backend_meta.get("version", rs.__version__))

    ext_path = getattr(rs, "__file__", None)
    topology = dict(rs.probe_system_topology())
    memory = dict(rs.probe_system_memory())
    filters = list(backend_meta.get("filters") or rs.supported_filters())

    gil_fn = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = bool(gil_fn()) if callable(gil_fn) else True
    storage_medium_status = {
        "supported": bool(caps.get("storage_medium_detection", False)),
        "platform": platform.system(),
        "cwd_medium": rs.probe_storage_medium(os.getcwd()),
        "offline_storage_policies": ["sequential", "warn_sequential", "fail_fast"],
    }

    env_values = {k: os.environ[k] for k in _ENV_KEYS if k in os.environ}

    return {
        "name": "netcdf-rust",
        "version": version,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "gil_enabled": gil_enabled,
        },
        "zero_c_linkage": _probe_zero_c_linkage(ext_path),
        "resource_budget": {
            "active_budget": _serialize_budget(),
            "active_num_threads": get_num_threads(),
            "env": env_values,
        },
        "system": {
            "topology": topology,
            "memory": memory,
        },
        "storage_medium": storage_medium_status,
        "filters": filters,
        "backend_info": backend_meta,
        "capabilities": caps,
        "xarray_backend": _probe_xarray_backend(),
        "optional_deps": _probe_optional_deps(),
    }


def _fmt_bytes(value: Any) -> str:
    if not isinstance(value, (int, float)) or value <= 0:
        return "n/a"
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    num = float(value)
    for unit in units:
        if num < 1024.0 or unit == units[-1]:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TiB"


def format_doctor_report(report: dict[str, Any], *, as_json: bool = False) -> str:
    """Format a :func:`doctor` report as human-readable text or JSON."""
    if as_json:
        return json.dumps(report, indent=2, sort_keys=True) + "\n"

    py = report["python"]
    zc = report["zero_c_linkage"]
    rb = report["resource_budget"]
    topo = report["system"]["topology"]
    mem = report["system"]["memory"]
    xr = report["xarray_backend"]

    linkage_label = (
        "clean (no libnetcdf/libhdf5)"
        if zc["clean"] is True
        else ("LINKED: " + ", ".join(zc["linked_c_libs"]))
        if zc["clean"] is False
        else "unchecked"
    )
    lines = [
        f"netcdf-rust {report['version']}",
        f"Python: {py['implementation']} {py['version']} ({py['platform']}, gil_enabled={py['gil_enabled']})",
        f"Zero-C linkage: {linkage_label}",
        (
            f"CPUs: logical={topo.get('logical_cpus')} physical={topo.get('physical_cpus')} "
            f"allocation={topo.get('allocation_cpus')} numa_nodes={topo.get('numa_nodes')} "
            f"source={topo.get('probe_source')}"
        ),
        (
            f"Memory: total={_fmt_bytes(mem.get('total_bytes'))} "
            f"available={_fmt_bytes(mem.get('available_bytes'))} "
            f"cgroup_limit={_fmt_bytes(mem.get('cgroup_limit_bytes'))}"
        ),
        (
            f"Resource budget: active_num_threads={rb.get('active_num_threads')} "
            f"active_budget={'set' if rb.get('active_budget') else 'none'}"
        ),
        f"xarray backend: installed={xr['installed']} registered={xr['registered']}",
        (
            f"Storage medium: cwd={report.get('storage_medium', {}).get('cwd_medium', 'unknown')} "
            f"(detection={report.get('storage_medium', {}).get('supported', False)})"
        ),
        f"Filters: {len(report['filters'])} built-in codec entries",
    ]
    if rb.get("env"):
        env_pairs = ", ".join(f"{k}={v}" for k, v in sorted(rb["env"].items()))
        lines.append(f"Env: {env_pairs}")
    return "\n".join(lines) + "\n"
