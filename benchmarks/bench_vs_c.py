#!/usr/bin/env python3
"""Reproducible benchmark suite comparing netcdf-rust vs netCDF4 and h5netcdf.

Benchmarks four scenarios on deterministic synthetic NetCDF-4 fixtures:
1. Cold metadata open
2. Compressed 4D slicing (deflate + shuffle)
3. Multi-threaded concurrent reads (ThreadPoolExecutor across slices)
4. Multi-file dataset open and reduction (open_mfdataset)

Outputs structured JSON, Markdown summary, and an optional standalone SVG chart
with zero plotting-library dependencies.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import importlib.util
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any


def _available_engines() -> list[str]:
    engines = ["netcdf-rust"]
    for mod, eng in (("netCDF4", "netcdf4"), ("h5netcdf", "h5netcdf")):
        if importlib.util.find_spec(mod) is not None:
            engines.append(eng)
    return engines


def _create_fixtures(root: Path, *, mf_count: int = 8) -> tuple[Path, list[Path]]:
    import numpy as np  # noqa: TID251
    import xarray as xr  # noqa: TID251

    rng = np.random.default_rng(42)
    single = root / "era_like_4d.nc"
    t, z, y, x = 16, 8, 64, 64
    arr = rng.normal(loc=270.0, scale=15.0, size=(t, z, y, x)).astype(np.float32)
    ds = xr.Dataset(
        {
            "ta": (
                ("time", "plev", "lat", "lon"),
                arr,
                {"units": "K", "standard_name": "air_temperature"},
            ),
            "zg": (
                ("time", "plev", "lat", "lon"),
                (arr * 20.0).astype(np.float32),
                {"units": "m", "standard_name": "geopotential_height"},
            ),
        },
        coords={
            "time": ("time", np.arange(t, dtype=np.float64), {"units": "days since 2020-01-01"}),
            "plev": ("plev", np.linspace(1000.0, 100.0, z, dtype=np.float32), {"units": "hPa"}),
            "lat": ("lat", np.linspace(-90.0, 90.0, y, dtype=np.float32), {"units": "degrees_north"}),
            "lon": ("lon", np.linspace(0.0, 357.5, x, dtype=np.float32), {"units": "degrees_east"}),
        },
        attrs={"title": "synthetic benchmark fixture"},
    )
    enc = {
        v: {"zlib": True, "complevel": 3, "shuffle": True, "chunksizes": (2, 4, 32, 32)}
        for v in ("ta", "zg")
    }
    ds.to_netcdf(single, format="NETCDF4", engine="netcdf4", encoding=enc)

    mf_paths: list[Path] = []
    for idx in range(mf_count):
        p = root / f"mf_{idx:02d}.nc"
        part = xr.Dataset(
            {
                "ta": (
                    ("time", "lat", "lon"),
                    rng.normal(loc=270.0 + idx, scale=5.0, size=(4, 64, 64)).astype(np.float32),
                    {"units": "K"},
                )
            },
            coords={
                "time": (
                    "time",
                    np.arange(idx * 4, (idx + 1) * 4, dtype=np.float64),
                    {"units": "days since 2020-01-01"},
                ),
                "lat": ("lat", np.linspace(-90.0, 90.0, 64, dtype=np.float32)),
                "lon": ("lon", np.linspace(0.0, 357.5, 64, dtype=np.float32)),
            },
        )
        part.to_netcdf(
            p,
            format="NETCDF4",
            engine="netcdf4",
            encoding={"ta": {"zlib": True, "complevel": 2, "shuffle": True, "chunksizes": (2, 32, 32)}},
        )
        mf_paths.append(p)
    return single, mf_paths


def _time_repeats(fn: Any, *, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples_ms), 3),
        "min_ms": round(min(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
    }


def _bench_engine(
    engine: str,
    single: Path,
    mf_paths: list[Path],
    *,
    warmup: int,
    repeats: int,
    workers: int,
) -> dict[str, dict[str, float]]:
    import xarray as xr  # noqa: TID251

    open_kwargs: dict[str, Any] = {"engine": engine}
    if engine == "netcdf-rust":
        open_kwargs["cache"] = False

    def cold_open() -> None:
        with xr.open_dataset(single, **open_kwargs) as ds:
            _ = list(ds.data_vars)
            _ = dict(ds.sizes)

    def slice_4d() -> None:
        with xr.open_dataset(single, **open_kwargs) as ds:
            arr = ds["ta"].isel(time=slice(2, 14, 2), plev=slice(1, 7), lat=slice(8, 56), lon=slice(8, 56))
            _ = float(arr.values.mean())

    def concurrent_reads() -> None:
        def read_one(t_idx: int) -> float:
            with xr.open_dataset(single, **open_kwargs) as ds:
                return float(ds["ta"].isel(time=t_idx).values.mean())

        with ThreadPoolExecutor(max_workers=workers) as pool:
            _ = list(pool.map(read_one, range(min(workers * 2, 16))))

    def mf_open() -> None:
        kwargs: dict[str, Any] = {"combine": "by_coords", "engine": engine}
        with xr.open_mfdataset(mf_paths, **kwargs) as ds:
            _ = float(ds["ta"].mean().compute())

    results: dict[str, dict[str, float]] = {
        "cold_metadata_open": _time_repeats(cold_open, warmup=warmup, repeats=repeats),
        "compressed_4d_slice": _time_repeats(slice_4d, warmup=warmup, repeats=repeats),
        "concurrent_reads": _time_repeats(concurrent_reads, warmup=warmup, repeats=repeats),
    }
    try:
        results["open_mfdataset"] = _time_repeats(mf_open, warmup=max(0, warmup - 1), repeats=repeats)
    except Exception:
        results["open_mfdataset"] = {"median_ms": -1.0, "min_ms": -1.0, "max_ms": -1.0}
    return results


def render_svg(report: dict[str, Any]) -> str:
    """Render a clean grouped horizontal bar chart SVG comparing median latency (ms)."""
    scenarios = ["cold_metadata_open", "compressed_4d_slice", "concurrent_reads", "open_mfdataset"]
    labels = {
        "cold_metadata_open": "Cold Metadata Open",
        "compressed_4d_slice": "Compressed 4D Slice",
        "concurrent_reads": "Concurrent Reads",
        "open_mfdataset": "open_mfdataset Mean",
    }
    colors = {
        "netcdf-rust": "#0f766e",
        "netcdf4": "#475569",
        "h5netcdf": "#6366f1",
    }
    engines = list(report["results"].keys())
    width = 820
    row_h = 26
    group_gap = 28
    top_pad = 78
    left_pad = 195
    right_pad = 110
    chart_w = width - left_pad - right_pad
    height = top_pad + len(scenarios) * (len(engines) * row_h + group_gap) + 52

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="34" font-size="18" font-weight="700" fill="#0f172a">netcdf-rust vs C-backed Engines (Median Latency, Lower Is Better)</text>',
        f'<text x="24" y="54" font-size="12" fill="#475569">{html.escape(report["environment_summary"])}</text>',
    ]

    # Legend
    lx = width - right_pad - len(engines) * 115
    for i, eng in enumerate(engines):
        x = max(24, lx + i * 115)
        col = colors.get(eng, "#334155")
        lines.append(f'<rect x="{x}" y="62" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{x + 17}" y="72" font-size="12" fill="#1e293b">{html.escape(eng)}</text>')

    y = top_pad + 18
    for scen in scenarios:
        vals = [
            report["results"][eng].get(scen, {}).get("median_ms", -1.0)
            for eng in engines
        ]
        pos_vals = [v for v in vals if v > 0]
        vmax = max(pos_vals) if pos_vals else 1.0
        lines.append(
            f'<text x="{left_pad - 14}" y="{y + (len(engines) * row_h) / 2}" text-anchor="end" '
            f'font-size="13" font-weight="600" fill="#0f172a">{html.escape(labels[scen])}</text>'
        )
        for eng, val in zip(engines, vals):
            col = colors.get(eng, "#334155")
            if val > 0:
                bw = max(4.0, (val / vmax) * chart_w)
                lines.append(f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
                lines.append(
                    f'<text x="{left_pad + bw + 8:.1f}" y="{y + 13}" font-size="11.5" fill="#334155">{val:.2f} ms</text>'
                )
            else:
                lines.append(f'<text x="{left_pad}" y="{y + 13}" font-size="11" fill="#94a3b8">n/a</text>')
            y += row_h
        y += group_gap

    lines.append(
        f'<text x="24" y="{height - 16}" font-size="11" fill="#64748b">Generated by benchmarks/bench_vs_c.py on synthetic deflated NetCDF-4 fixtures (seed=42).</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    engines = list(report["results"].keys())
    header = "| Scenario | " + " | ".join(f"{e} (ms)" for e in engines) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in engines) + " |"
    rows = [header, sep]
    for scen in ("cold_metadata_open", "compressed_4d_slice", "concurrent_reads", "open_mfdataset"):
        cells = []
        for e in engines:
            v = report["results"][e].get(scen, {}).get("median_ms", -1.0)
            cells.append(f"{v:.3f}" if v > 0 else "n/a")
        rows.append(f"| `{scen}` | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark netcdf-rust vs netCDF4 and h5netcdf.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mf-count", type=int, default=8)
    parser.add_argument("--engines", default=None, help="Comma-separated engine list.")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path.")
    parser.add_argument("--svg-out", default=None, help="Optional SVG chart output path.")
    args = parser.parse_args(argv)

    engines = (
        [e.strip() for e in args.engines.split(",") if e.strip()]
        if args.engines
        else _available_engines()
    )
    cpu_count = os.cpu_count() or 1
    env_summary = (
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
        f"{cpu_count} logical CPUs, workers={args.workers}, repeats={args.repeats}"
    )
    with tempfile.TemporaryDirectory(prefix="nc_bench_") as tmp:
        root = Path(tmp)
        single, mf_paths = _create_fixtures(root, mf_count=args.mf_count)
        results: dict[str, dict[str, dict[str, float]]] = {}
        for eng in engines:
            results[eng] = _bench_engine(
                eng,
                single,
                mf_paths,
                warmup=args.warmup,
                repeats=args.repeats,
                workers=args.workers,
            )

    report: dict[str, Any] = {
        "environment_summary": env_summary,
        "parameters": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "workers": args.workers,
            "mf_count": args.mf_count,
        },
        "results": results,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.svg_out:
        Path(args.svg_out).write_text(render_svg(report), encoding="utf-8")
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
