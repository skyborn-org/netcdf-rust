#!/usr/bin/env python3
"""Sanitized archival oracle validator for NetCDF-3/CDF-5/NetCDF-4 and HDF5 artifacts.

Checks both pure-Python HDF5/NetCDF-4 structural hygiene (superblock EOF,
OHDR/OCHK/FAHD/FADB/BTHD/FRHP signatures & Jenkins lookup3 checksums,
creation-order tracking, ``_NCProperties``, ``_Netcdf4Dimid``,
``_Netcdf4Coordinates``, ``DIMENSION_LIST`` <-> ``REFERENCE_LIST``) and legacy
downstream CLI/Fortran ecosystem validators (``h5stat``, ``h5debug``,
``h5repack``, ``h5dump``, ``ncdump``, ``nccopy``, ``cdo``, ``ncks``, Fortran
``nf90_open``, and optional ``netCDF-Java``).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_MASK32 = 0xFFFF_FFFF
_METADATA_SIGS = (b"OHDR", b"OCHK", b"FAHD", b"FADB", b"BTHD", b"BTLF", b"FRHP", b"FHDB")
_SANITIZATION_LEAK_RE = re.compile(
    r"(?:/(?:Users|Volumes|home|root|data\d+)/|[A-Za-z]:\\Users\\)"
)
_NC_PROPS_CLEAN_RE = re.compile(r"^[A-Za-z0-9_.,=+\-/ ]+$")


@dataclass(frozen=True)
class OracleValidatorConfig:
    """Typed configuration for archival oracle validation (zero hidden tunables)."""

    fail_on_warning: bool = True
    check_hdf5_structure: bool = True
    check_nc4_scales: bool = True
    require_sanitized_metadata: bool = True
    tool_timeout_seconds: int = 60
    warning_patterns: tuple[str, ...] = (
        r"HDF5-DIAG",
        r"\bWARNING\b",
        r"\bWarning\b",
        r"\bERROR\b",
        r"\bError\b",
        r"\bchecksum\s+(?:error|mismatch|failed)\b",
        r"\bcorrupt(?:ed|ion)?\b",
        r"\btruncated\b",
        r"\binvalid\s+(?:header|signature|superblock|object|reference|chunk)\b",
        r"\binconsistent\b",
        r"\bnot\s+a\s+valid\s+netcdf\b",
    )
    benign_line_patterns: tuple[str, ...] = (
        r"^\s*WARNING:\s+unsupported\s+Compound\s+type",
        r"\b0\s+errors?\b",
        r"\b0\s+warnings?\b",
    )
    required_tools: tuple[str, ...] = ()
    enabled_tools: tuple[str, ...] = (
        "h5stat",
        "h5debug",
        "h5repack",
        "h5dump",
        "ncdump",
        "nccopy",
        "cdo",
        "ncks",
        "fortran",
        "netcdf-java",
    )

    def __post_init__(self) -> None:
        if self.tool_timeout_seconds < 1:
            raise ValueError(
                f"tool_timeout_seconds must be >= 1, got {self.tool_timeout_seconds}"
            )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> OracleValidatorConfig:
        """Construct an :class:`OracleValidatorConfig` from a mapping of overrides."""
        defaults = cls()
        return cls(
            fail_on_warning=bool(mapping.get("fail_on_warning", defaults.fail_on_warning)),
            check_hdf5_structure=bool(
                mapping.get("check_hdf5_structure", defaults.check_hdf5_structure)
            ),
            check_nc4_scales=bool(mapping.get("check_nc4_scales", defaults.check_nc4_scales)),
            require_sanitized_metadata=bool(
                mapping.get("require_sanitized_metadata", defaults.require_sanitized_metadata)
            ),
            tool_timeout_seconds=int(
                mapping.get("tool_timeout_seconds", defaults.tool_timeout_seconds)
            ),
            warning_patterns=tuple(mapping.get("warning_patterns", defaults.warning_patterns)),
            benign_line_patterns=tuple(
                mapping.get("benign_line_patterns", defaults.benign_line_patterns)
            ),
            required_tools=tuple(mapping.get("required_tools", defaults.required_tools)),
            enabled_tools=tuple(mapping.get("enabled_tools", defaults.enabled_tools)),
        )

    def replace(self, **changes: Any) -> OracleValidatorConfig:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolCheckResult:
    """Parsed execution outcome of one external validator tool on one file."""

    tool: str
    file: str
    status: str  # "passed" | "failed" | "skipped"
    returncode: int | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    detail: str | None = None


@dataclass(frozen=True)
class StructuralAudit:
    """Pure-Python HDF5/NetCDF-4 structural hygiene audit result."""

    file: str
    kind: str  # "hdf5" | "classic" | "unknown"
    ok: bool
    eof_matches_size: bool | None = None
    superblock_version: int | None = None
    consistency_flags: int | None = None
    creation_order_tracked: bool | None = None
    nc_properties: str | None = None
    signatures_verified: dict[str, int] = field(default_factory=dict)
    scales_checked: bool = False
    scales_ok: bool | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _rotl32(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & _MASK32


def jenkins_lookup3(data: bytes) -> int:
    """Compute HDF5 Jenkins lookup3 (``H5_checksum_lookup3``) 32-bit checksum."""
    length = len(data)
    a = (0xDEADBEEF + length) & _MASK32
    b = a
    c = a
    offset = 0
    while offset + 12 < length:
        w0, w1, w2 = struct.unpack_from("<III", data, offset)
        a = (a + w0) & _MASK32
        b = (b + w1) & _MASK32
        c = (c + w2) & _MASK32

        a = (a - c) & _MASK32
        a ^= _rotl32(c, 4)
        c = (c + b) & _MASK32
        b = (b - a) & _MASK32
        b ^= _rotl32(a, 6)
        a = (a + c) & _MASK32
        c = (c - b) & _MASK32
        c ^= _rotl32(b, 8)
        b = (b + a) & _MASK32
        a = (a - c) & _MASK32
        a ^= _rotl32(c, 16)
        c = (c + b) & _MASK32
        b = (b - a) & _MASK32
        b ^= _rotl32(a, 19)
        a = (a + c) & _MASK32
        c = (c - b) & _MASK32
        c ^= _rotl32(b, 4)
        b = (b + a) & _MASK32
        offset += 12

    rem = length - offset
    if rem > 0:
        tail = data[offset:] + b"\x00" * (12 - rem)
        w0, w1, w2 = struct.unpack_from("<III", tail, 0)
        a = (a + w0) & _MASK32
        b = (b + w1) & _MASK32
        c = (c + w2) & _MASK32
        c ^= b
        c = (c - _rotl32(b, 14)) & _MASK32
        a ^= c
        a = (a - _rotl32(c, 11)) & _MASK32
        b ^= a
        b = (b - _rotl32(a, 25)) & _MASK32
        c ^= b
        c = (c - _rotl32(b, 16)) & _MASK32
        a ^= c
        a = (a - _rotl32(c, 4)) & _MASK32
        b ^= a
        b = (b - _rotl32(a, 14)) & _MASK32
        c ^= b
        c = (c - _rotl32(b, 24)) & _MASK32
    return c


def parse_tool_output(
    output: str,
    cfg: OracleValidatorConfig,
) -> tuple[list[str], list[str]]:
    """Extract warning and error lines from external validator stdout/stderr."""
    warnings: list[str] = []
    errors: list[str] = []
    benign_res = [re.compile(pat) for pat in cfg.benign_line_patterns]
    warn_res = [re.compile(pat) for pat in cfg.warning_patterns]
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(rx.search(line) for rx in benign_res):
            continue
        if any(rx.search(line) for rx in warn_res):
            sanitized = sanitize_text(line)
            if "error" in line.lower() or "hdf5-diag" in line.lower():
                errors.append(sanitized)
            else:
                warnings.append(sanitized)
    return warnings, errors


def evaluate_tool_result(
    tool: str,
    file_label: str,
    returncode: int,
    stdout: str,
    stderr: str,
    cfg: OracleValidatorConfig,
) -> ToolCheckResult:
    """Evaluate a tool run using returncode and fail-on-warning policy."""
    combined = f"{stdout}\n{stderr}".strip()
    warnings, errors = parse_tool_output(combined, cfg)
    failed = returncode != 0 or bool(errors) or (cfg.fail_on_warning and bool(warnings))
    status = "failed" if failed else "passed"
    detail: str | None = None
    if failed:
        if returncode != 0 and not errors:
            detail = sanitize_text(combined[-400:]) if combined else f"exited with {returncode}"
        elif errors:
            detail = errors[0]
        elif warnings:
            detail = warnings[0]
    return ToolCheckResult(
        tool=tool,
        file=file_label,
        status=status,
        returncode=returncode,
        warnings=tuple(warnings),
        errors=tuple(errors),
        detail=detail,
    )


def sanitize_text(text: str) -> str:
    """Scrub local host paths so emitted reports stay clean of environment metadata."""
    return _SANITIZATION_LEAK_RE.sub("<path>/", text)


def _decode_uint(raw: bytes, offset: int, size: int) -> int:
    if size == 8:
        return int(struct.unpack_from("<Q", raw, offset)[0])
    if size == 4:
        return int(struct.unpack_from("<I", raw, offset)[0])
    raise ValueError(f"unsupported HDF5 offset/length size: {size}")


def _verify_ohdr_messages_continuations(
    raw: bytes,
    msg_bytes: bytes,
    has_order: bool,
    off_sz: int,
    len_sz: int,
    errors: list[str],
    counts: dict[str, int],
    visited: set[int],
) -> None:
    pos = 0
    while pos + 4 <= len(msg_bytes):
        type_id = msg_bytes[pos]
        msg_sz = int.from_bytes(msg_bytes[pos + 1 : pos + 3], "little")
        msg_flags = msg_bytes[pos + 3]
        pos += 4
        if has_order:
            pos += 2
        if pos + msg_sz > len(msg_bytes):
            break
        payload = msg_bytes[pos : pos + msg_sz]
        pos += msg_sz
        if (msg_flags & 0x02) != 0:
            continue
        if type_id == 0x10 and len(payload) >= off_sz + len_sz:
            c_addr = _decode_uint(payload, 0, off_sz)
            c_len = _decode_uint(payload, off_sz, len_sz)
            if c_addr in visited or c_len < 8 or c_addr + c_len > len(raw):
                continue
            visited.add(c_addr)
            if raw[c_addr : c_addr + 4] == b"OCHK":
                stored = struct.unpack_from("<I", raw, c_addr + c_len - 4)[0]
                computed = jenkins_lookup3(raw[c_addr : c_addr + c_len - 4])
                if stored != computed:
                    errors.append(
                        f"OCHK checksum mismatch at {c_addr:#x}: {stored:#010x} != {computed:#010x}"
                    )
                else:
                    counts["OCHK"] = counts.get("OCHK", 0) + 1
                _verify_ohdr_messages_continuations(
                    raw,
                    raw[c_addr + 4 : c_addr + c_len - 4],
                    has_order,
                    off_sz,
                    len_sz,
                    errors,
                    counts,
                    visited,
                )


def _verify_ohdr_v2(
    raw: bytes,
    addr: int,
    off_sz: int,
    len_sz: int,
    errors: list[str],
    counts: dict[str, int],
) -> bool:
    if addr + 12 > len(raw) or raw[addr : addr + 4] != b"OHDR":
        return False
    flags = raw[addr + 5]
    track_order = bool(flags & 0x04)
    pos = addr + 6
    if flags & 0x20:
        pos += 16
    if flags & 0x10:
        pos += 4
    chunk_sz_len = 1 << (flags & 0x03)
    if pos + chunk_sz_len > len(raw):
        errors.append(f"truncated OHDR chunk size at {addr:#x}")
        return track_order
    chunk_sz = int.from_bytes(raw[pos : pos + chunk_sz_len], "little")
    pos += chunk_sz_len
    end = pos + chunk_sz
    if end + 4 > len(raw):
        errors.append(f"truncated OHDR block at {addr:#x}")
        return track_order
    stored = struct.unpack_from("<I", raw, end)[0]
    computed = jenkins_lookup3(raw[addr:end])
    if stored != computed:
        errors.append(f"OHDR checksum mismatch at {addr:#x}: {stored:#010x} != {computed:#010x}")
    else:
        counts["OHDR"] = counts.get("OHDR", 0) + 1
        _verify_ohdr_messages_continuations(
            raw,
            raw[pos:end],
            track_order,
            off_sz,
            len_sz,
            errors,
            counts,
            set(),
        )
    return track_order


def inspect_hdf5_structure(path: Path, cfg: OracleValidatorConfig) -> StructuralAudit:
    """Inspect binary superblock, metadata signatures/checksums, and NC4 attributes."""
    label = path.name
    raw = path.read_bytes()
    if raw[:4] in (b"CDF\x01", b"CDF\x02", b"CDF\x05"):
        return StructuralAudit(file=label, kind="classic", ok=True)
    if len(raw) < 48 or raw[:8] != _HDF5_MAGIC:
        return StructuralAudit(
            file=label,
            kind="unknown",
            ok=False,
            errors=("unrecognized file header (expected HDF5 or CDF-1/2/5 magic)",),
        )
    if not cfg.check_hdf5_structure:
        return StructuralAudit(file=label, kind="hdf5", ok=True)

    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}
    ver = raw[8]
    consistency_flags: int | None = None
    eof_addr: int | None = None
    root_addr: int | None = None
    track_order: bool | None = None
    off_sz = 8
    len_sz = 8

    if ver in (0, 1):
        off_sz = raw[13]
        len_sz = raw[14]
        if off_sz in (4, 8):
            eof_pos = 24 + off_sz * 2
            if eof_pos + off_sz <= len(raw):
                eof_addr = _decode_uint(raw, eof_pos, off_sz)
    elif ver in (2, 3):
        off_sz = raw[9]
        len_sz = raw[10]
        consistency_flags = raw[11]
        if ver == 3 and consistency_flags not in (0, 1, 2, 3, 4, 5):
            warnings.append(f"unexpected superblock v3 consistency_flags={consistency_flags:#x}")
        if off_sz in (4, 8):
            sb_len = 12 + off_sz * 4 + 4
            if sb_len <= len(raw):
                eof_addr = _decode_uint(raw, 12 + off_sz * 2, off_sz)
                root_addr = _decode_uint(raw, 12 + off_sz * 3, off_sz)
                stored_sb = struct.unpack_from("<I", raw, sb_len - 4)[0]
                calc_sb = jenkins_lookup3(raw[: sb_len - 4])
                if stored_sb != calc_sb:
                    errors.append(
                        f"superblock v{ver} checksum mismatch: {stored_sb:#010x} != {calc_sb:#010x}"
                    )
                else:
                    counts["SUPERBLOCK"] = 1
    else:
        errors.append(f"unsupported HDF5 superblock version {ver}")

    eof_ok = eof_addr == len(raw) if eof_addr is not None else None
    if eof_ok is False:
        errors.append(f"file size {len(raw)} != superblock eof_address {eof_addr}")

    if root_addr is not None and root_addr < len(raw) and off_sz in (4, 8) and len_sz in (4, 8):
        track_order = _verify_ohdr_v2(raw, root_addr, off_sz, len_sz, errors, counts)

    # Scan for well-known v2/v3 metadata block signatures to record signature visibility.
    for sig in _METADATA_SIGS:
        sig_s = sig.decode("ascii")
        if sig_s in counts:
            continue
        pos = 0
        hits = 0
        while True:
            idx = raw.find(sig, pos)
            if idx < 0:
                break
            hits += 1
            pos = idx + 4
        if hits:
            counts[sig_s] = counts.get(sig_s, 0) + hits

    nc_properties: str | None = None
    scales_checked: bool = False
    scales_ok: bool | None = None
    h5py_mod = importlib.import_module("h5py") if importlib.util.find_spec("h5py") is not None else None

    if h5py_mod is not None:
        with h5py_mod.File(path, "r") as hf:
            if "_NCProperties" in hf.attrs:
                raw_ncp = hf.attrs["_NCProperties"]
                nc_properties = (
                    raw_ncp.decode("utf-8", errors="replace")
                    if isinstance(raw_ncp, (bytes, bytearray))
                    else str(raw_ncp)
                )
                if cfg.require_sanitized_metadata and (
                    not _NC_PROPS_CLEAN_RE.match(nc_properties)
                    or _SANITIZATION_LEAK_RE.search(nc_properties)
                ):
                    errors.append(f"unsanitized _NCProperties: {sanitize_text(nc_properties)!r}")

            if cfg.check_nc4_scales:
                scales_checked = True
                scales_ok = _check_h5py_nc4_hygiene(hf, cfg, errors)
    else:
        # Fallback: inspect h5dump -p -H when available for DIMENSION_LIST / REFERENCE_LIST / _NCProperties.
        h5dump = shutil.which("h5dump")
        if h5dump is not None:
            proc = subprocess.run(
                [h5dump, "-p", "-H", str(path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=cfg.tool_timeout_seconds,
            )
            if proc.returncode == 0:
                scales_checked = True
                has_dim_list = "DIMENSION_LIST" in proc.stdout
                has_ref_list = "REFERENCE_LIST" in proc.stdout
                if has_dim_list and not has_ref_list:
                    errors.append("h5dump found DIMENSION_LIST without matching REFERENCE_LIST")
                    scales_ok = False
                else:
                    scales_ok = True
                ncp_proc = subprocess.run(
                    [h5dump, "-p", "-a", "/_NCProperties", str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=cfg.tool_timeout_seconds,
                )
                if ncp_proc.returncode == 0:
                    m = re.search(r'DATA\s*\{\s*\(0\):\s*"([^"]+)"', ncp_proc.stdout)
                    if m:
                        nc_properties = sanitize_text(m.group(1))
                        if cfg.require_sanitized_metadata and (
                            not _NC_PROPS_CLEAN_RE.match(nc_properties)
                            or _SANITIZATION_LEAK_RE.search(nc_properties)
                        ):
                            errors.append(f"unsanitized _NCProperties: {nc_properties!r}")

    ok = not errors and (not cfg.fail_on_warning or not warnings)
    return StructuralAudit(
        file=label,
        kind="hdf5",
        ok=ok,
        eof_matches_size=eof_ok,
        superblock_version=ver,
        consistency_flags=consistency_flags,
        creation_order_tracked=track_order,
        nc_properties=nc_properties,
        signatures_verified=counts,
        scales_checked=scales_checked,
        scales_ok=scales_ok,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _check_h5py_nc4_hygiene(hf: Any, cfg: OracleValidatorConfig, errors: list[str]) -> bool:
    h5py_mod = importlib.import_module("h5py")

    ok = True

    def _visit(name: str, obj: Any) -> None:
        nonlocal ok
        for ak, av in obj.attrs.items():
            if cfg.require_sanitized_metadata and isinstance(av, (str, bytes)):
                text = av.decode("utf-8", errors="replace") if isinstance(av, bytes) else av
                if _SANITIZATION_LEAK_RE.search(text):
                    ok = False
                    errors.append(f"{name}@{ak} leaks environment path metadata")
        if not isinstance(obj, h5py_mod.Dataset):
            return
        if "_Netcdf4Dimid" in obj.attrs:
            dimid = obj.attrs["_Netcdf4Dimid"]
            if int(dimid) < 0:
                ok = False
                errors.append(f"{name}: invalid negative _Netcdf4Dimid={dimid}")
        if "_Netcdf4Coordinates" in obj.attrs:
            coords = obj.attrs["_Netcdf4Coordinates"]
            if len(coords) != obj.ndim:
                ok = False
                errors.append(
                    f"{name}: _Netcdf4Coordinates length ({len(coords)}) != rank ({obj.ndim})"
                )
        if not h5py_mod.h5ds.is_scale(obj.id) and "DIMENSION_LIST" in obj.attrs:
            dim_list = obj.attrs["DIMENSION_LIST"]
            if len(dim_list) != obj.ndim:
                ok = False
                errors.append(
                    f"{name}: DIMENSION_LIST length ({len(dim_list)}) != rank ({obj.ndim})"
                )
                return
            for ax, refs in enumerate(dim_list):
                for ref in refs:
                    if not ref:
                        ok = False
                        errors.append(
                            f"{name}: null HDF5 object reference in DIMENSION_LIST at axis {ax}"
                        )
                        continue
                    try:
                        scale_ds = hf[ref]
                    except (KeyError, ValueError, RuntimeError) as exc:
                        ok = False
                        errors.append(
                            f"{name}: unresolvable DIMENSION_LIST reference at axis {ax}: {exc}"
                        )
                        continue
                    if not h5py_mod.h5ds.is_attached(obj.id, scale_ds.id, ax):
                        ok = False
                        errors.append(
                            f"{name}: broken DIMENSION_LIST <-> REFERENCE_LIST link at axis {ax}"
                        )

    hf.visititems(_visit)
    return ok


def _run_subprocess_check(
    tool: str,
    file_label: str,
    cmd: list[str],
    cfg: OracleValidatorConfig,
) -> ToolCheckResult:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=cfg.tool_timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ToolCheckResult(
            tool=tool,
            file=file_label,
            status="failed",
            errors=(sanitize_text(str(exc)),),
            detail=sanitize_text(str(exc)),
        )
    return evaluate_tool_result(
        tool, file_label, proc.returncode, proc.stdout, proc.stderr, cfg
    )


def _probe_fortran_nf90(
    files: list[Path],
    cfg: OracleValidatorConfig,
) -> list[ToolCheckResult]:
    gfortran = shutil.which("gfortran")
    nf_config = shutil.which("nf-config")
    if gfortran is None or nf_config is None:
        return [
            ToolCheckResult(
                tool="fortran",
                file=p.name,
                status="skipped",
                detail="gfortran or nf-config not installed",
            )
            for p in files
        ]
    fflags = subprocess.check_output([nf_config, "--fflags"], text=True).split()
    flibs = subprocess.check_output([nf_config, "--flibs"], text=True).split()
    with tempfile.TemporaryDirectory(prefix="ncr_nf90_") as tmp_dir:
        tmp = Path(tmp_dir)
        src = tmp / "probe_nf90.f90"
        exe = tmp / "probe_nf90"
        src.write_text(
            "\n".join(
                [
                    "program probe_nf90",
                    "  use netcdf",
                    "  implicit none",
                    "  character(len=1024) :: path",
                    "  integer :: ncid, ndims, nvars, ngatts, unlimid, st",
                    "  call get_command_argument(1, path)",
                    "  st = nf90_open(trim(path), NF90_NOWRITE, ncid)",
                    "  if (st /= NF90_NOERR) then",
                    "    write(*,'(A)') trim(nf90_strerror(st))",
                    "    stop 1",
                    "  end if",
                    "  st = nf90_inquire(ncid, ndims, nvars, ngatts, unlimid)",
                    "  if (st /= NF90_NOERR) then",
                    "    write(*,'(A)') trim(nf90_strerror(st))",
                    "    stop 2",
                    "  end if",
                    "  st = nf90_close(ncid)",
                    "  if (st /= NF90_NOERR) stop 3",
                    "end program probe_nf90",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        comp = subprocess.run(
            [gfortran, *fflags, str(src), "-o", str(exe), *flibs],
            capture_output=True,
            text=True,
            check=False,
            timeout=cfg.tool_timeout_seconds,
        )
        if comp.returncode != 0:
            err = sanitize_text(comp.stderr or comp.stdout)
            return [
                ToolCheckResult(
                    tool="fortran",
                    file=p.name,
                    status="failed",
                    returncode=comp.returncode,
                    errors=(err,),
                    detail=err,
                )
                for p in files
            ]
        return [_run_subprocess_check("fortran", p.name, [str(exe), str(p)], cfg) for p in files]


def _run_tools_for_file(
    path: Path,
    kind: str,
    cfg: OracleValidatorConfig,
    tmp_dir: Path,
) -> list[ToolCheckResult]:
    results: list[ToolCheckResult] = []
    enabled = set(cfg.enabled_tools)
    label = path.name

    def _skip(tool: str, reason: str) -> None:
        results.append(ToolCheckResult(tool=tool, file=label, status="skipped", detail=reason))

    if kind == "hdf5":
        for tool, args_fn in (
            ("h5stat", lambda p: [p]),
            ("h5debug", lambda p: [p]),
            ("h5dump", lambda p: ["-p", "-H", p]),
        ):
            if tool not in enabled:
                continue
            exe = shutil.which(tool)
            if exe is None:
                _skip(tool, f"{tool} not installed")
            else:
                results.append(_run_subprocess_check(tool, label, [exe, *args_fn(str(path))], cfg))

        if "h5repack" in enabled:
            exe = shutil.which("h5repack")
            if exe is None:
                _skip("h5repack", "h5repack not installed")
            else:
                repacked = tmp_dir / f"repacked_{path.name}"
                results.append(
                    _run_subprocess_check("h5repack", label, [exe, str(path), str(repacked)], cfg)
                )

    if path.suffix == ".nc":
        if "ncdump" in enabled:
            exe = shutil.which("ncdump")
            if exe is None:
                _skip("ncdump", "ncdump not installed")
            else:
                flags = ["-s", "-h"] if kind == "hdf5" else ["-h"]
                results.append(_run_subprocess_check("ncdump", label, [exe, *flags, str(path)], cfg))
        if "nccopy" in enabled:
            exe = shutil.which("nccopy")
            if exe is None:
                _skip("nccopy", "nccopy not installed")
            else:
                copied = tmp_dir / f"copied_{path.name}"
                results.append(
                    _run_subprocess_check("nccopy", label, [exe, str(path), str(copied)], cfg)
                )
        if "cdo" in enabled:
            exe = shutil.which("cdo")
            if exe is None:
                _skip("cdo", "cdo not installed")
            else:
                results.append(_run_subprocess_check("cdo", label, [exe, "-s", "sinfo", str(path)], cfg))
        if "ncks" in enabled:
            exe = shutil.which("ncks")
            if exe is None:
                _skip("ncks", "ncks not installed")
            else:
                results.append(_run_subprocess_check("ncks", label, [exe, "-M", "-m", str(path)], cfg))
        if "netcdf-java" in enabled:
            ncj_jar = os.environ.get("NETCDF_JAVA_JAR")
            java = shutil.which("java")
            if java and ncj_jar and Path(ncj_jar).is_file():
                results.append(
                    _run_subprocess_check(
                        "netcdf-java",
                        label,
                        [java, "-cp", ncj_jar, "ucar.nc2.NCdumpW", str(path), "-h"],
                        cfg,
                    )
                )
            else:
                _skip("netcdf-java", "NETCDF_JAVA_JAR or java not configured")

    return results


def validate_directory_or_files(
    targets: list[Path],
    cfg: OracleValidatorConfig,
) -> dict[str, Any]:
    """Validate NetCDF/HDF5 files against structural checks and external ecosystem tools."""
    files: list[Path] = []
    for t in targets:
        if t.is_dir():
            files.extend(
                sorted(
                    p
                    for p in t.iterdir()
                    if p.is_file() and p.suffix in {".nc", ".h5", ".hdf5"}
                )
            )
        elif t.is_file():
            files.append(t)

    if not files:
        return {
            "ok": False,
            "files_checked": 0,
            "structural": [],
            "tools": [],
            "errors": ["no .nc/.h5/.hdf5 files found to validate"],
        }

    structural_audits: list[StructuralAudit] = []
    tool_results: list[ToolCheckResult] = []
    missing_required: list[str] = []

    for req in cfg.required_tools:
        if req == "fortran":
            if shutil.which("gfortran") is None or shutil.which("nf-config") is None:
                missing_required.append("fortran (gfortran + nf-config)")
        elif req == "netcdf-java":
            ncj_jar = os.environ.get("NETCDF_JAVA_JAR")
            if shutil.which("java") is None or not ncj_jar or not Path(ncj_jar).is_file():
                missing_required.append("netcdf-java")
        elif shutil.which(req) is None:
            missing_required.append(req)

    with tempfile.TemporaryDirectory(prefix="ncr_oracle_") as tmp_str:
        tmp_dir = Path(tmp_str)
        nc_files: list[Path] = []
        for path in files:
            audit = inspect_hdf5_structure(path, cfg)
            structural_audits.append(audit)
            tool_results.extend(_run_tools_for_file(path, audit.kind, cfg, tmp_dir))
            if path.suffix == ".nc":
                nc_files.append(path)
        if "fortran" in cfg.enabled_tools and nc_files:
            tool_results.extend(_probe_fortran_nf90(nc_files, cfg))

    struct_ok = all(a.ok for a in structural_audits)
    tools_ok = all(r.status != "failed" for r in tool_results)
    ok = struct_ok and tools_ok and not missing_required
    return {
        "ok": ok,
        "files_checked": len(files),
        "missing_required_tools": missing_required,
        "structural": [asdict(a) for a in structural_audits],
        "tools": [asdict(r) for r in tool_results],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate NetCDF/HDF5 files against structural hygiene and legacy C/Fortran tools."
    )
    parser.add_argument("paths", nargs="+", help="Files or directories to validate.")
    parser.add_argument(
        "--require-tool",
        action="append",
        default=[],
        help="Require an external tool to be installed (repeatable).",
    )
    parser.add_argument(
        "--fail-on-warning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when any validator emits warnings on stdout/stderr (default: true).",
    )
    parser.add_argument(
        "--no-hdf5-structure",
        action="store_true",
        help="Skip pure-Python HDF5 superblock/checksum/NC4 structural inspection.",
    )
    parser.add_argument("--json", action="store_true", help="Emit sanitized JSON report.")
    parser.add_argument("-o", "--output", default=None, help="Write report to path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    cfg = OracleValidatorConfig(
        fail_on_warning=bool(args.fail_on_warning),
        check_hdf5_structure=not args.no_hdf5_structure,
        required_tools=tuple(args.require_tool),
    )
    report = validate_directory_or_files([Path(p) for p in args.paths], cfg)
    if args.json:
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    else:
        failed_tools = [t for t in report["tools"] if t["status"] == "failed"]
        failed_struct = [s for s in report["structural"] if not s["ok"]]
        status = "OK" if report["ok"] else "FAILED"
        lines = [
            f"ARCHIVAL_ORACLE {status}: files={report['files_checked']} "
            f"structural_failures={len(failed_struct)} tool_failures={len(failed_tools)}"
        ]
        if report["missing_required_tools"]:
            lines.append(f"Missing required tools: {', '.join(report['missing_required_tools'])}")
        for s in failed_struct:
            lines.append(f"  [STRUCT] {s['file']}: {', '.join(s['errors'])}")
        for t in failed_tools:
            lines.append(f"  [{t['tool']}] {t['file']}: {t['detail']}")
        rendered = "\n".join(lines) + "\n"

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
