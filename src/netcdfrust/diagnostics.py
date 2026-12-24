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
import struct
import subprocess
import sys
from typing import Any

from .budget import get_num_threads, get_resource_budget

_C_LIB_RE = re.compile(r"^(?:lib)?(?:netcdf|hdf5)(?:[0-9._-]|$)", re.IGNORECASE)
_PE_MAX_SECTIONS = 96
_PE_MAX_IMPORT_DESCRIPTORS = 4096
_PE_MAX_DLL_NAME_BYTES = 512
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


def _is_c_lib_name(name: str) -> bool:
    base = os.path.basename(name.replace("\\", "/"))
    return bool(_C_LIB_RE.match(base))


def _line_links_c_lib(line: str) -> bool:
    tokens = line.split()
    if not tokens:
        return False
    # Inspect library basenames (first token and resolved target after "=>")
    # so directory names in the install path cannot trigger false positives.
    candidates = [tokens[0]]
    if len(tokens) >= 3 and tokens[1] == "=>":
        candidates.append(tokens[2])
    return any(_is_c_lib_name(tok) for tok in candidates)


def _read_pe_import_dlls(path: str) -> list[str] | None:
    """Parse PE32/PE32+ import directory DLL names using stdlib ``struct``."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None

    nbytes = len(data)
    if nbytes < 64 or data[:2] != b"MZ":
        return None

    (e_lfanew,) = struct.unpack_from("<I", data, 0x3C)
    if e_lfanew < 64 or e_lfanew + 24 > nbytes:
        return None
    if data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        return None

    coff_off = e_lfanew + 4
    num_sections = struct.unpack_from("<H", data, coff_off + 2)[0]
    size_of_opt = struct.unpack_from("<H", data, coff_off + 16)[0]
    opt_off = coff_off + 20
    sec_off = opt_off + size_of_opt
    if size_of_opt < 2 or sec_off > nbytes:
        return None
    if num_sections > _PE_MAX_SECTIONS or sec_off + num_sections * 40 > nbytes:
        return None

    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x10B:  # PE32
        data_dir_rel = 96
    elif magic == 0x20B:  # PE32+
        data_dir_rel = 112
    else:
        return None

    if size_of_opt < data_dir_rel:
        return None
    num_rva_and_sizes = struct.unpack_from("<I", data, opt_off + data_dir_rel - 4)[0]
    if num_rva_and_sizes <= 1:
        return []
    if size_of_opt < data_dir_rel + 16:
        return None

    import_rva, import_size = struct.unpack_from("<II", data, opt_off + data_dir_rel + 8)
    if import_rva == 0 or import_size == 0:
        return []
    if import_size < 20:
        return None

    sections: list[tuple[int, int, int, int]] = []
    for idx in range(num_sections):
        entry_off = sec_off + idx * 40
        virt_size, virt_addr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry_off + 8)
        sections.append((virt_addr, max(virt_size, raw_size), raw_size, raw_ptr))

    def rva_to_offset(rva: int, size: int = 1) -> int | None:
        if size <= 0:
            return None
        for virt_addr, span, raw_size, raw_ptr in sections:
            if virt_addr <= rva and rva + size <= virt_addr + span:
                rel = rva - virt_addr
                if rel + size > raw_size:
                    return None
                off = raw_ptr + rel
                if off + size > nbytes:
                    return None
                return off
        return None

    import_off = rva_to_offset(import_rva, 20)
    if import_off is None:
        return None

    total_slots = import_size // 20
    max_entries = min(total_slots, _PE_MAX_IMPORT_DESCRIPTORS)
    dlls: list[str] = []
    terminated = False
    for idx in range(max_entries):
        desc_off = rva_to_offset(import_rva + idx * 20, 20)
        if desc_off is None:
            return None
        desc = data[desc_off : desc_off + 20]
        if desc == b"\x00" * 20:
            terminated = True
            break
        name_rva = struct.unpack_from("<I", desc, 12)[0]
        if name_rva == 0:
            return None
        name_off = rva_to_offset(name_rva)
        if name_off is None:
            return None
        nul_idx = data.find(b"\x00", name_off, min(nbytes, name_off + _PE_MAX_DLL_NAME_BYTES))
        if nul_idx <= name_off:
            return None
        dlls.append(data[name_off:nul_idx].decode("latin-1"))
    if not terminated and total_slots > _PE_MAX_IMPORT_DESCRIPTORS:
        return None
    return dlls


def _linkage_result(
    ext_path: str | None,
    *,
    tool: str | None,
    checked: bool,
    clean: bool | None,
    linked_c_libs: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "extension_path": ext_path,
        "tool": tool,
        "checked": checked,
        "clean": clean,
        "linked_c_libs": [] if linked_c_libs is None else linked_c_libs,
    }


def _probe_zero_c_linkage(ext_path: str | None) -> dict[str, Any]:
    if not ext_path or not os.path.isfile(ext_path):
        return _linkage_result(ext_path, tool=None, checked=False, clean=None)

    system = platform.system()
    if system == "Windows":
        dlls = _read_pe_import_dlls(ext_path)
        if dlls is None:
            return _linkage_result(ext_path, tool="pe_imports", checked=False, clean=None)
        linked = [dll for dll in dlls if _is_c_lib_name(dll)]
        return _linkage_result(
            ext_path,
            tool="pe_imports",
            checked=True,
            clean=len(linked) == 0,
            linked_c_libs=linked,
        )

    cmd: list[str] | None = None
    if system == "Linux" and shutil.which("ldd"):
        cmd = ["ldd", ext_path]
    elif system == "Darwin" and shutil.which("otool"):
        cmd = ["otool", "-L", ext_path]

    if cmd is None:
        return _linkage_result(ext_path, tool=None, checked=False, clean=None)

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return _linkage_result(ext_path, tool=cmd[0], checked=False, clean=None)

    output = f"{proc.stdout}\n{proc.stderr}"
    linked = [line.strip() for line in output.splitlines() if _line_links_c_lib(line)]
    return _linkage_result(
        ext_path,
        tool=cmd[0],
        checked=proc.returncode == 0,
        clean=len(linked) == 0 if proc.returncode == 0 else None,
        linked_c_libs=linked,
    )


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
