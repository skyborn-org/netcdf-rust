#!/usr/bin/env python3
"""End-to-end HDD-protected (io_concurrency=1) vs default parallel vs netCDF4 benchmark.

Measures read-to-RAM scaling, compute-thread scaling behind fixed sequential disk I/O,
single-file read performance, and NetCDF-4 write performance + bit-exact readback parity
using a fresh isolated subprocess per measurement for uncontaminated RSS tracking.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.dont_write_bytecode = True

_MARKER = "BENCH_JSON:"


def _parse_int_list(raw: str, name: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        val = int(token)
        if val <= 0:
            raise ValueError(f"--{name} values must be positive integers, got {val}")
        values.append(val)
    if not values:
        raise ValueError(f"--{name} must contain at least one positive integer")
    return values


def _read_proc_vmhwm_bytes() -> int | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _peak_rss_bytes() -> tuple[int, int | None]:
    ru_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_bytes = ru_raw if sys.platform == "darwin" else ru_raw * 1024
    vmhwm_bytes = _read_proc_vmhwm_bytes()
    return int(ru_bytes), vmhwm_bytes


def _effective_peak_rss_mib(ru_bytes: int, vmhwm_bytes: int | None) -> float:
    peak = vmhwm_bytes if vmhwm_bytes is not None else ru_bytes
    return round(peak / (1024.0 * 1024.0), 3)


def _array_digest(arr: Any) -> dict[str, Any]:
    import numpy as np  # noqa: TID251

    np_arr = np.asarray(arr)
    hasher = hashlib.sha256()
    if np_arr.ndim == 0:
        le_arr = np_arr.astype(np_arr.dtype.newbyteorder("<"), copy=False)
        hasher.update(le_arr.tobytes())
    elif np_arr.flags.c_contiguous and np_arr.dtype.byteorder in ("<", "|", "=" if sys.byteorder == "little" else ""):
        hasher.update(memoryview(np_arr).cast("B"))
    else:
        for idx in range(np_arr.shape[0]):
            sl = np.ascontiguousarray(np_arr[idx])
            if sl.dtype.byteorder not in ("<", "|") and not (
                sl.dtype.byteorder == "=" and sys.byteorder == "little"
            ):
                sl = sl.astype(sl.dtype.newbyteorder("<"))
            hasher.update(memoryview(sl).cast("B"))

    nan_count = 0
    if np.issubdtype(np_arr.dtype, np.floating):
        for idx in range(np_arr.shape[0]) if np_arr.ndim > 0 else [None]:
            part = np_arr if idx is None else np_arr[idx]
            nan_count += int(np.isnan(part).sum())

    return {
        "shape": [int(s) for s in np_arr.shape],
        "dtype": str(np_arr.dtype),
        "nbytes": int(np_arr.nbytes),
        "nan_count": nan_count,
        "sha256": hasher.hexdigest(),
    }


def _create_smoke_fixtures(root: Path, count: int = 4) -> tuple[list[str], str]:
    import numpy as np  # noqa: TID251
    import xarray as xr  # noqa: TID251

    rng = np.random.default_rng(42)
    t_len, z_len, y_len, x_len = 8, 4, 16, 16
    paths: list[str] = []
    for idx in range(count):
        arr = rng.normal(loc=270.0 + idx, scale=10.0, size=(t_len, z_len, y_len, x_len)).astype(
            np.float32
        )
        arr[idx % t_len, 1, 2, 3] = np.nan
        ds = xr.Dataset(
            {
                "ta": (
                    ("time", "lev", "lat", "lon"),
                    arr,
                    {"units": "K", "long_name": "air_temperature"},
                )
            },
            coords={
                "time": (
                    "time",
                    np.arange(idx * t_len, (idx + 1) * t_len, dtype=np.float64),
                    {"units": "days since 2020-01-01"},
                ),
                "lev": ("lev", np.linspace(1000.0, 250.0, z_len, dtype=np.float32)),
                "lat": ("lat", np.linspace(-60.0, 60.0, y_len, dtype=np.float32)),
                "lon": ("lon", np.linspace(0.0, 337.5, x_len, dtype=np.float32)),
            },
        )
        out = root / f"synthetic_4d_{idx:02d}.nc"
        ds.to_netcdf(
            out,
            format="NETCDF4",
            engine="netcdf4",
            encoding={"ta": {"zlib": True, "complevel": 1, "shuffle": True, "chunksizes": (2, 2, 8, 8)}},
        )
        paths.append(str(out))
    return paths, "ta"


def _extract_mf_summary(ds: Any, var: str) -> dict[str, Any]:
    backend = ds[var].variable._data
    while hasattr(backend, "array"):
        backend = backend.array
    store = getattr(backend, "_store", None)
    if store is not None and callable(getattr(store, "plan_summary", None)):
        return dict(store.plan_summary())
    return {}


def _worker_probe(payload: dict[str, Any]) -> dict[str, Any]:
    import netcdfrust as ncr

    paths: list[str] = payload["paths"]
    requested_var: str | None = payload.get("var")
    with ncr.open(paths[0]) as ds:
        storage_medium = ds.storage_medium
        filesystem_kind = ds.filesystem_kind
        var = requested_var
        if var is None:
            candidates = []
            for vname, vobj in ds.variables.items():
                if vname in ds.dimensions:
                    continue
                candidates.append((len(vobj.shape), int(vobj.size), vname))
            if not candidates:
                raise RuntimeError("no non-coordinate data variables found")
            candidates.sort(reverse=True)
            var = candidates[0][2]
        if var not in ds.variables:
            raise KeyError(f"variable {var!r} not found in {paths[0]}")
        vobj = ds.variables[var]
        shape = [int(s) for s in vobj.shape]
        dtype = str(vobj.dtype)
        chunks = getattr(vobj, "chunks", None)
        chunksizes = [int(c) for c in chunks] if chunks else None

    if chunksizes is None:
        import xarray as xr  # noqa: TID251

        with xr.open_dataset(paths[0], engine="netcdf-rust", decode_times=False) as xds:
            pref = xds[var].encoding.get("preferred_chunks")
            if isinstance(pref, dict) and pref:
                chunksizes = [int(pref[d]) for d in xds[var].dims if d in pref]

    caps = ncr.capabilities()
    return {
        "var": var,
        "per_file_shape": shape,
        "dtype": dtype,
        "chunksizes": chunksizes,
        "storage_medium": storage_medium,
        "filesystem_kind": filesystem_kind,
        "storage_medium_detection": bool(caps.get("storage_medium_detection", False)),
        "single_file_decoupled_io": bool(caps.get("single_file_decoupled_io", False)),
        "has_netcdf4": importlib.util.find_spec("netCDF4") is not None,
    }


def _worker_single_read(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np  # noqa: TID251

    path = payload["path"]
    var = payload["var"]
    mode = payload["mode"]
    io_concurrency = int(payload["io_concurrency"])
    threads = payload.get("threads")

    storage_medium = "unknown"
    filesystem_kind = "unknown"
    single_file_decoupled_runs = 0

    if mode in ("nr_hdd", "nr_parallel"):
        import netcdfrust as ncr
        from netcdfrust.budget import PlannerPolicy

        open_kwargs: dict[str, Any] = {}
        if threads is not None:
            open_kwargs["num_threads"] = int(threads)
        if mode == "nr_hdd":
            open_kwargs["io_concurrency"] = io_concurrency
        else:
            open_kwargs["policy"] = PlannerPolicy(auto_detect_storage_io=False)

        t0 = time.perf_counter()
        with ncr.open(path, **open_kwargs) as ds:
            storage_medium = ds.storage_medium
            filesystem_kind = ds.filesystem_kind
            arr = np.asarray(ds[var][:])
            single_file_decoupled_runs = int(ds.single_file_decoupled_runs)
        wall_s = time.perf_counter() - t0
    elif mode == "netcdf4":
        import netCDF4 as nc  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        with nc.Dataset(path, "r") as ds:
            ds.set_auto_maskandscale(False)
            arr = np.asarray(ds.variables[var][:])
        wall_s = time.perf_counter() - t0
    else:
        raise ValueError(f"unsupported single_read mode: {mode!r}")

    digest = _array_digest(arr)
    ru_bytes, vmhwm_bytes = _peak_rss_bytes()
    return {
        "wall_s": wall_s,
        "ru_maxrss_bytes": ru_bytes,
        "vmhwm_bytes": vmhwm_bytes,
        "peak_rss_mib": _effective_peak_rss_mib(ru_bytes, vmhwm_bytes),
        "storage_medium": storage_medium,
        "filesystem_kind": filesystem_kind,
        "single_file_decoupled_runs": single_file_decoupled_runs,
        "decoupled_pipeline_runs": 0,
        "digest": digest,
    }


def _worker_mf_read(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np  # noqa: TID251

    paths: list[str] = payload["paths"]
    var: str = payload["var"]
    mode: str = payload["mode"]
    io_concurrency = int(payload["io_concurrency"])
    threads = payload.get("threads")

    storage_medium = payload.get("probed_storage_medium", "unknown")
    filesystem_kind = payload.get("probed_filesystem_kind", "unknown")
    decoupled_pipeline_runs = 0
    resolved_io_concurrency: int | None = None
    flat_threads: int | None = None

    if mode in ("nr_hdd", "nr_parallel"):
        import netcdfrust as ncr
        from netcdfrust.budget import PlannerPolicy
        from netcdfrust.session import PlannedSession

        eff_threads = int(threads) if threads is not None else None
        mf_kwargs: dict[str, Any] = {
            "combine": "by_coords",
            "chunks": None,
            "num_threads": eff_threads,
        }
        if mode == "nr_hdd":
            mf_kwargs["io_concurrency"] = io_concurrency
        else:
            mf_kwargs["session"] = PlannedSession(
                policy=PlannerPolicy(auto_detect_storage_io=False),
                num_threads=eff_threads,
            )

        t0 = time.perf_counter()
        ds = ncr.open_mfdataset(paths, **mf_kwargs)
        try:
            arr = np.asarray(ds[var].values)
            summary = _extract_mf_summary(ds, var)
        finally:
            ds.close()
        wall_s = time.perf_counter() - t0
        storage_medium = str(summary.get("storage_medium", storage_medium))
        decoupled_pipeline_runs = int(summary.get("decoupled_pipeline_runs", 0))
        resolved_io_concurrency = summary.get("io_concurrency")
        flat_threads = summary.get("flat_threads")
    elif mode == "netcdf4":
        import xarray as xr  # noqa: TID251

        t0 = time.perf_counter()
        ds = xr.open_mfdataset(paths, engine="netcdf4", combine="by_coords", chunks=None)
        try:
            arr = np.asarray(ds[var].values)
        finally:
            ds.close()
        wall_s = time.perf_counter() - t0
    else:
        raise ValueError(f"unsupported mf_read mode: {mode!r}")

    digest = _array_digest(arr)
    ru_bytes, vmhwm_bytes = _peak_rss_bytes()
    return {
        "wall_s": wall_s,
        "ru_maxrss_bytes": ru_bytes,
        "vmhwm_bytes": vmhwm_bytes,
        "peak_rss_mib": _effective_peak_rss_mib(ru_bytes, vmhwm_bytes),
        "storage_medium": storage_medium,
        "filesystem_kind": filesystem_kind,
        "decoupled_pipeline_runs": decoupled_pipeline_runs,
        "single_file_decoupled_runs": 0,
        "resolved_io_concurrency": resolved_io_concurrency,
        "flat_threads": flat_threads,
        "digest": digest,
    }


def _prepare_write_dataset(
    src_path: str,
    var: str,
    max_slices: int | None,
) -> tuple[Any, dict[str, Any], tuple[int, ...] | None]:
    import xarray as xr  # noqa: TID251

    with xr.open_dataset(src_path, engine="netcdf-rust", decode_times=False, mask_and_scale=False) as ds:
        da = ds[var]
        if max_slices is not None and da.ndim >= 1:
            lead_dim = str(da.dims[0])
            da = da.isel({lead_dim: slice(0, int(max_slices))})
        pref = da.encoding.get("preferred_chunks")
        raw_chunks: tuple[int, ...] | None = None
        if isinstance(pref, dict) and pref:
            raw_chunks = tuple(
                min(int(pref[d]), int(da.sizes[d])) for d in da.dims if d in pref
            )
        sub_ds = xr.Dataset({var: da.load()})

    for vname in list(sub_ds.variables):
        sub_ds[vname].encoding.clear()
    digest = _array_digest(sub_ds[var].values)
    return sub_ds, digest, raw_chunks


def _worker_write(payload: dict[str, Any]) -> dict[str, Any]:
    src_path: str = payload["src_path"]
    out_path = Path(payload["out_path"])
    var: str = payload["var"]
    mode: str = payload["mode"]
    max_slices: int | None = payload.get("max_slices")
    complevel = int(payload.get("complevel", 4))

    sub_ds, src_digest, raw_chunks = _prepare_write_dataset(src_path, var, max_slices)
    enc: dict[str, Any] = {}
    if mode == "nr_uncompressed":
        enc = {var: {"zlib": False}}
        write_fn = lambda: __import__("netcdfrust").to_netcdf(  # noqa: E731
            sub_ds, out_path, format="NETCDF4", encoding=enc
        )
    elif mode == "nr_zlib":
        var_enc: dict[str, Any] = {"zlib": True, "complevel": complevel, "shuffle": True}
        if raw_chunks is not None:
            var_enc["chunksizes"] = raw_chunks
        enc = {var: var_enc}
        write_fn = lambda: __import__("netcdfrust").to_netcdf(  # noqa: E731
            sub_ds, out_path, format="NETCDF4", encoding=enc
        )
    elif mode == "nr_zstd":
        var_enc = {"compression": "zstd", "complevel": 3, "shuffle": True}
        if raw_chunks is not None:
            var_enc["chunksizes"] = raw_chunks
        enc = {var: var_enc}
        write_fn = lambda: __import__("netcdfrust").to_netcdf(  # noqa: E731
            sub_ds, out_path, format="NETCDF4", encoding=enc
        )
    elif mode == "nc4_uncompressed":
        enc = {var: {"zlib": False}}
        write_fn = lambda: sub_ds.to_netcdf(  # noqa: E731
            out_path, format="NETCDF4", engine="netcdf4", encoding=enc
        )
    elif mode == "nc4_zlib":
        var_enc = {"zlib": True, "complevel": complevel, "shuffle": True}
        if raw_chunks is not None:
            var_enc["chunksizes"] = raw_chunks
        enc = {var: var_enc}
        write_fn = lambda: sub_ds.to_netcdf(  # noqa: E731
            out_path, format="NETCDF4", engine="netcdf4", encoding=enc
        )
    else:
        raise ValueError(f"unsupported write mode: {mode!r}")

    t0 = time.perf_counter()
    write_fn()
    wall_s = time.perf_counter() - t0
    ru_bytes, vmhwm_bytes = _peak_rss_bytes()
    output_bytes = int(out_path.stat().st_size)

    return {
        "wall_s": wall_s,
        "ru_maxrss_bytes": ru_bytes,
        "vmhwm_bytes": vmhwm_bytes,
        "peak_rss_mib": _effective_peak_rss_mib(ru_bytes, vmhwm_bytes),
        "output_bytes": output_bytes,
        "output_mib": round(output_bytes / (1024.0 * 1024.0), 3),
        "digest": src_digest,
    }


def _worker_verify_write(payload: dict[str, Any]) -> dict[str, Any]:
    import netcdfrust as ncr
    import numpy as np  # noqa: TID251

    out_path = payload["out_path"]
    var = payload["var"]
    reader = payload["reader"]
    if reader == "netcdf-rust":
        with ncr.open(out_path) as ds:
            arr = np.asarray(ds[var][:])
    elif reader == "netcdf4":
        import netCDF4 as nc  # type: ignore[import-not-found]

        with nc.Dataset(out_path, "r") as ds:
            ds.set_auto_maskandscale(False)
            arr = np.asarray(ds.variables[var][:])
    else:
        raise ValueError(f"unsupported verify reader: {reader!r}")
    return {"digest": _array_digest(arr)}


def _run_worker_subprocess(payload: dict[str, Any]) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-json", json.dumps(payload)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker failed (mode={payload.get('worker_mode')} rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARKER):
            return json.loads(line[len(_MARKER) :])
    raise RuntimeError(f"worker output missing {_MARKER} marker:\n{proc.stdout}")


def _check_parity(digest: dict[str, Any], ref_digest: dict[str, Any]) -> dict[str, Any]:
    sha_match = digest["sha256"] == ref_digest["sha256"]
    shape_match = digest["shape"] == ref_digest["shape"]
    dtype_match = digest["dtype"] == ref_digest["dtype"]
    nan_match = digest["nan_count"] == ref_digest["nan_count"]
    exact = sha_match and shape_match and dtype_match and nan_match
    return {
        "sha256": digest["sha256"],
        "sha256_match": sha_match,
        "shape": digest["shape"],
        "dtype": digest["dtype"],
        "nan_count": digest["nan_count"],
        "max_abs_diff": 0.0 if exact else None,
        "nan_mask_mismatches": 0 if exact else None,
        "bit_exact": exact,
    }


def _aggregate_read_runs(
    runs: list[dict[str, Any]],
    ref_digest: dict[str, Any],
) -> dict[str, Any]:
    walls = [float(r["wall_s"]) for r in runs]
    rss_vals = [float(r["peak_rss_mib"]) for r in runs]
    med_wall = statistics.median(walls)
    nbytes = int(runs[0]["digest"]["nbytes"])
    payload_mib = nbytes / (1024.0 * 1024.0)
    payload_mb = nbytes / 1_000_000.0
    first_sha = runs[0]["digest"]["sha256"]
    if any(r["digest"]["sha256"] != first_sha for r in runs):
        raise AssertionError("inconsistent sha256 across benchmark repeats")
    parity = _check_parity(runs[0]["digest"], ref_digest)
    last = runs[-1]
    return {
        "repeats": len(runs),
        "wall_s": round(med_wall, 4),
        "min_wall_s": round(min(walls), 4),
        "max_wall_s": round(max(walls), 4),
        "payload_mib": round(payload_mib, 2),
        "throughput_mib_s": round(payload_mib / med_wall, 2) if med_wall > 0 else 0.0,
        "throughput_mb_s": round(payload_mb / med_wall, 2) if med_wall > 0 else 0.0,
        "peak_rss_mib": round(statistics.median(rss_vals), 2),
        "max_rss_mib": round(max(rss_vals), 2),
        "storage_medium": last.get("storage_medium", "unknown"),
        "filesystem_kind": last.get("filesystem_kind", "unknown"),
        "decoupled_pipeline_runs": int(last.get("decoupled_pipeline_runs", 0)),
        "single_file_decoupled_runs": int(last.get("single_file_decoupled_runs", 0)),
        "resolved_io_concurrency": last.get("resolved_io_concurrency"),
        "flat_threads": last.get("flat_threads"),
        "parity": parity,
    }


def _aggregate_write_runs(
    runs: list[dict[str, Any]],
    readback_ok: bool,
    readback_readers: list[str],
) -> dict[str, Any]:
    walls = [float(r["wall_s"]) for r in runs]
    rss_vals = [float(r["peak_rss_mib"]) for r in runs]
    med_wall = statistics.median(walls)
    payload_bytes = int(runs[0]["digest"]["nbytes"])
    payload_mib = payload_bytes / (1024.0 * 1024.0)
    output_bytes = int(runs[0]["output_bytes"])
    output_mib = output_bytes / (1024.0 * 1024.0)
    return {
        "repeats": len(runs),
        "wall_s": round(med_wall, 4),
        "min_wall_s": round(min(walls), 4),
        "max_wall_s": round(max(walls), 4),
        "payload_mib": round(payload_mib, 2),
        "output_bytes": output_bytes,
        "output_mib": round(output_mib, 2),
        "compression_ratio": round(payload_bytes / output_bytes, 2) if output_bytes > 0 else 0.0,
        "payload_throughput_mib_s": round(payload_mib / med_wall, 2) if med_wall > 0 else 0.0,
        "disk_throughput_mib_s": round(output_mib / med_wall, 2) if med_wall > 0 else 0.0,
        "peak_rss_mib": round(statistics.median(rss_vals), 2),
        "bit_exact_readback": readback_ok,
        "readback_readers": readback_readers,
        "sha256": runs[0]["digest"]["sha256"],
        "shape": runs[0]["digest"]["shape"],
        "dtype": runs[0]["digest"]["dtype"],
        "nan_count": runs[0]["digest"]["nan_count"],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# HDD-Protected vs Parallel vs netCDF4 Scaling Evaluation",
        "",
        f"- Environment: `{report['environment_summary']}`",
        f"- Storage probe: `storage_medium={report['probe']['storage_medium']}`, "
        f"`filesystem_kind={report['probe']['filesystem_kind']}`",
        f"- Per-file variable: `{report['probe']['var']}` "
        f"`shape={report['probe']['per_file_shape']}` `dtype={report['probe']['dtype']}`",
        "",
    ]

    single = report.get("single_file_read", {})
    if single:
        lines.extend(
            [
                "## Single-File Read-to-RAM (`netcdfrust.open` vs `netCDF4.Dataset`)",
                "",
                "| Mode | Wall (s) | Throughput (MiB/s) | Peak RSS (MiB) | `single_file_decoupled_runs` | Bit-Exact |",
                "| :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for mode, row in single.items():
            lines.append(
                f"| `{mode}` | {row['wall_s']:.4f} | {row['throughput_mib_s']:.2f} | "
                f"{row['peak_rss_mib']:.2f} | {row['single_file_decoupled_runs']} | "
                f"{row['parity']['bit_exact']} |"
            )
        lines.append("")

    mf_rows = report.get("file_count_scaling", [])
    if mf_rows:
        lines.extend(
            [
                "## Multi-File Read-to-RAM Scaling (`open_mfdataset`)",
                "",
                "| Files (`N`) | Shape | Payload (MiB) | Mode | Wall (s) | Throughput (MiB/s) | Peak RSS (MiB) | `decoupled_pipeline_runs` | Bit-Exact |",
                "| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for item in mf_rows:
            n_files = item["count"]
            for mode, row in item["modes"].items():
                lines.append(
                    f"| {n_files} | `{row['parity']['shape']}` | {row['payload_mib']:.2f} | "
                    f"`{mode}` | {row['wall_s']:.4f} | {row['throughput_mib_s']:.2f} | "
                    f"{row['peak_rss_mib']:.2f} | {row['decoupled_pipeline_runs']} | "
                    f"{row['parity']['bit_exact']} |"
                )
        lines.append("")

    thread_rows = report.get("thread_scaling", [])
    if thread_rows:
        lines.extend(
            [
                "## Compute-Thread Scaling Under Fixed Sequential I/O",
                "",
                "| Files (`N`) | `io_concurrency` | Threads | Wall (s) | Throughput (MiB/s) | Speedup vs 1T | Peak RSS (MiB) | `decoupled_pipeline_runs` | Bit-Exact |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        base_wall = thread_rows[0]["result"]["wall_s"] if thread_rows else 1.0
        for item in thread_rows:
            row = item["result"]
            speedup = base_wall / row["wall_s"] if row["wall_s"] > 0 else 0.0
            lines.append(
                f"| {item['count']} | {item['io_concurrency']} | {item['threads']} | "
                f"{row['wall_s']:.4f} | {row['throughput_mib_s']:.2f} | {speedup:.2f}x | "
                f"{row['peak_rss_mib']:.2f} | {row['decoupled_pipeline_runs']} | "
                f"{row['parity']['bit_exact']} |"
            )
        lines.append("")

    writes = report.get("write_comparison", {})
    if writes:
        lines.extend(
            [
                "## NetCDF-4 Write Comparison (`to_netcdf` vs `netCDF4`)",
                "",
                "| Mode | Payload (MiB) | Output (MiB) | Ratio | Wall (s) | Payload (MiB/s) | Peak RSS (MiB) | Bit-Exact Readback |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for mode, row in writes.items():
            lines.append(
                f"| `{mode}` | {row['payload_mib']:.2f} | {row['output_mib']:.2f} | "
                f"{row['compression_ratio']:.2f}x | {row['wall_s']:.4f} | "
                f"{row['payload_throughput_mib_s']:.2f} | {row['peak_rss_mib']:.2f} | "
                f"{row['bit_exact_readback']} |"
            )
        lines.append("")

    return "\n".join(lines)


def _run_suite(args: argparse.Namespace) -> dict[str, Any]:
    counts_raw = args.counts if args.counts is not None else ("1,2" if args.smoke else "1,2,4,8")
    threads_raw = args.threads if args.threads is not None else ("1,2" if args.smoke else "1,2,4,8,16")
    counts = _parse_int_list(counts_raw, "counts")
    threads_list = _parse_int_list(threads_raw, "threads")

    smoke_tmp: tempfile.TemporaryDirectory[str] | None = None
    write_tmp: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.glob:
            paths = sorted(glob.glob(args.glob))
            if not paths:
                raise FileNotFoundError(f"no files matched --glob={args.glob!r}")
            requested_var = args.var
        elif args.smoke:
            smoke_tmp = tempfile.TemporaryDirectory(prefix="nc_hdd_smoke_")
            smoke_count = max(max(counts), min(args.thread_scale_count, 4), 2)
            paths, default_var = _create_smoke_fixtures(Path(smoke_tmp.name), count=smoke_count)
            requested_var = args.var or default_var
        else:
            raise ValueError("either --glob or --smoke must be specified")

        probe = _run_worker_subprocess({"worker_mode": "probe", "paths": paths, "var": requested_var})
        var = str(probe["var"])
        has_netcdf4 = bool(probe["has_netcdf4"])

        eff_counts = [c for c in counts if c <= len(paths)]
        if not eff_counts:
            raise ValueError(f"requested --counts={counts} exceed matched file count ({len(paths)})")

        # 1. Single-file read-to-RAM
        single_modes = ["nr_hdd", "nr_parallel"]
        if not args.skip_netcdf4_read and has_netcdf4:
            single_modes.append("netcdf4")
        single_raw: dict[str, list[dict[str, Any]]] = {}
        for mode in single_modes:
            single_raw[mode] = [
                _run_worker_subprocess(
                    {
                        "worker_mode": "single_read",
                        "path": paths[0],
                        "var": var,
                        "mode": mode,
                        "io_concurrency": args.io_concurrency,
                    }
                )
                for _ in range(args.repeats)
            ]
        single_ref = single_raw["nr_parallel"][0]["digest"]
        single_results = {
            mode: _aggregate_read_runs(runs, single_ref) for mode, runs in single_raw.items()
        }

        # 2. Multi-file read-to-RAM scaling
        mf_modes = ["nr_hdd", "nr_parallel"]
        if not args.skip_netcdf4_read and has_netcdf4:
            mf_modes.append("netcdf4")
        mf_scaling: list[dict[str, Any]] = []
        for count in eff_counts:
            sub_paths = paths[:count]
            mode_runs: dict[str, list[dict[str, Any]]] = {}
            for mode in mf_modes:
                mode_runs[mode] = [
                    _run_worker_subprocess(
                        {
                            "worker_mode": "mf_read",
                            "paths": sub_paths,
                            "var": var,
                            "mode": mode,
                            "io_concurrency": args.io_concurrency,
                            "probed_storage_medium": probe["storage_medium"],
                            "probed_filesystem_kind": probe["filesystem_kind"],
                        }
                    )
                    for _ in range(args.repeats)
                ]
            ref_digest = mode_runs["nr_parallel"][0]["digest"]
            mf_scaling.append(
                {
                    "count": count,
                    "modes": {
                        mode: _aggregate_read_runs(runs, ref_digest)
                        for mode, runs in mode_runs.items()
                    },
                }
            )

        # 3. Compute-thread scaling under fixed io_concurrency
        thread_count_n = min(args.thread_scale_count, len(paths))
        thread_paths = paths[:thread_count_n]
        thread_scaling: list[dict[str, Any]] = []
        thread_ref: dict[str, Any] | None = None
        for n_threads in threads_list:
            runs = [
                _run_worker_subprocess(
                    {
                        "worker_mode": "mf_read",
                        "paths": thread_paths,
                        "var": var,
                        "mode": "nr_hdd",
                        "io_concurrency": args.io_concurrency,
                        "threads": n_threads,
                        "probed_storage_medium": probe["storage_medium"],
                        "probed_filesystem_kind": probe["filesystem_kind"],
                    }
                )
                for _ in range(args.repeats)
            ]
            if thread_ref is None:
                thread_ref = runs[0]["digest"]
            thread_scaling.append(
                {
                    "count": thread_count_n,
                    "io_concurrency": args.io_concurrency,
                    "threads": n_threads,
                    "result": _aggregate_read_runs(runs, thread_ref),
                }
            )

        # 4. Write comparison
        write_results: dict[str, Any] = {}
        if not args.skip_write:
            if args.write_output_dir:
                write_dir = Path(args.write_output_dir)
                write_dir.mkdir(parents=True, exist_ok=True)
            else:
                write_tmp = tempfile.TemporaryDirectory(prefix="nc_hdd_write_")
                write_dir = Path(write_tmp.name)

            write_modes = ["nr_uncompressed", "nr_zlib", "nr_zstd"]
            if has_netcdf4:
                write_modes.extend(["nc4_uncompressed", "nc4_zlib"])

            for mode in write_modes:
                runs: list[dict[str, Any]] = []
                readback_ok = True
                readback_readers: list[str] = []
                for rep_idx in range(args.repeats):
                    out_file = write_dir / f"bench_write_{mode}_{rep_idx}.nc"
                    try:
                        res = _run_worker_subprocess(
                            {
                                "worker_mode": "write",
                                "src_path": paths[0],
                                "out_path": str(out_file),
                                "var": var,
                                "mode": mode,
                                "max_slices": args.write_max_slices,
                                "complevel": args.write_complevel,
                            }
                        )
                        runs.append(res)
                        if rep_idx == 0:
                            readers_to_check = ["netcdf-rust"]
                            if has_netcdf4 and not mode.endswith("_zstd"):
                                readers_to_check.append("netcdf4")
                            for reader in readers_to_check:
                                ver = _run_worker_subprocess(
                                    {
                                        "worker_mode": "verify_write",
                                        "out_path": str(out_file),
                                        "var": var,
                                        "reader": reader,
                                    }
                                )
                                parity = _check_parity(ver["digest"], res["digest"])
                                if not parity["bit_exact"]:
                                    readback_ok = False
                                readback_readers.append(reader)
                    finally:
                        out_file.unlink(missing_ok=True)
                write_results[mode] = _aggregate_write_runs(runs, readback_ok, readback_readers)

        import netcdfrust as ncr

        env_summary = (
            f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
            f"{os.cpu_count() or 1} logical CPUs, netcdf-rust {ncr.__version__}, "
            f"io_concurrency={args.io_concurrency}, repeats={args.repeats}"
        )
        return {
            "environment_summary": env_summary,
            "parameters": {
                "counts": eff_counts,
                "threads": threads_list,
                "thread_scale_count": thread_count_n,
                "io_concurrency": args.io_concurrency,
                "repeats": args.repeats,
                "skip_netcdf4_read": args.skip_netcdf4_read,
                "skip_write": args.skip_write,
                "write_max_slices": args.write_max_slices,
                "write_complevel": args.write_complevel,
                "smoke": bool(args.smoke),
                "matched_file_count": len(paths),
            },
            "probe": probe,
            "single_file_read": single_results,
            "file_count_scaling": mf_scaling,
            "thread_scaling": thread_scaling,
            "write_comparison": write_results,
        }
    finally:
        if smoke_tmp is not None:
            smoke_tmp.cleanup()
        if write_tmp is not None:
            write_tmp.cleanup()


def _dispatch_worker(worker_json: str) -> int:
    payload = json.loads(worker_json)
    mode = payload["worker_mode"]
    dispatch = {
        "probe": _worker_probe,
        "single_read": _worker_single_read,
        "mf_read": _worker_mf_read,
        "write": _worker_write,
        "verify_write": _worker_verify_write,
    }
    if mode not in dispatch:
        raise ValueError(f"unknown worker_mode: {mode!r}")
    result = dispatch[mode](payload)
    print(f"{_MARKER}{json.dumps(result)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end HDD-protected (io_concurrency=1) vs parallel vs netCDF4 scaling benchmark."
    )
    parser.add_argument("--glob", default=None, help="Glob pattern for NetCDF-4 input files.")
    parser.add_argument("--var", default=None, help="Variable name (auto-detected if omitted).")
    parser.add_argument(
        "--counts",
        default=None,
        help="Comma-separated file counts for read-to-RAM scaling (default: 1,2,4,8; 1,2 for --smoke).",
    )
    parser.add_argument(
        "--threads",
        default=None,
        help="Comma-separated CPU thread counts under fixed io_concurrency (default: 1,2,4,8,16; 1,2 for --smoke).",
    )
    parser.add_argument(
        "--thread-scale-count",
        type=int,
        default=4,
        help="Number of files used for compute-thread scaling (default: 4).",
    )
    parser.add_argument(
        "--io-concurrency",
        type=int,
        default=1,
        help="HDD-protected io_concurrency setting (default: 1).",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per measurement (default: 1).")
    parser.add_argument(
        "--skip-netcdf4-read",
        action="store_true",
        help="Skip netCDF4 read-to-RAM runs when reusing prior baselines.",
    )
    parser.add_argument("--skip-write", action="store_true", help="Skip NetCDF-4 write comparison.")
    parser.add_argument(
        "--write-max-slices",
        type=int,
        default=None,
        help="Optional max leading-axis slices for write comparison.",
    )
    parser.add_argument(
        "--write-complevel",
        type=int,
        default=4,
        help="Deflate compression level for zlib write benchmarks (default: 4).",
    )
    parser.add_argument(
        "--write-output-dir",
        "--output-dir",
        dest="write_output_dir",
        default=None,
        help="Optional directory for temporary write .nc files (deleted after each measurement).",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report.")
    parser.add_argument("--md-out", default=None, help="Optional path to write Markdown report.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Generate tiny synthetic 4D NetCDF-4 fixtures in a temporary directory when --glob is omitted.",
    )
    parser.add_argument("--worker-json", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.worker_json is not None:
        return _dispatch_worker(args.worker_json)
    if args.io_concurrency <= 0:
        raise ValueError("--io-concurrency must be >= 1")
    if args.repeats <= 0:
        raise ValueError("--repeats must be >= 1")
    if args.thread_scale_count <= 0:
        raise ValueError("--thread-scale-count must be >= 1")
    if args.write_max_slices is not None and args.write_max_slices <= 0:
        raise ValueError("--write-max-slices must be >= 1")

    report = _run_suite(args)
    markdown = render_markdown(report)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
