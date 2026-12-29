"""End-to-end tests for NetcdfCatalog SQLite WAL indexing, querying, CLI, and mfdataset handoff."""

from __future__ import annotations

import json
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from netcdfrust import NetcdfCatalog


def _write_cf_cdf1(
    path: Path,
    *,
    source_id: str,
    experiment_id: str,
    member_id: str,
    times: list[float],
    lats: list[float],
    lons: list[float],
    val_offset: float = 0.0,
) -> None:
    buf = bytearray()

    def pad() -> None:
        while len(buf) % 4 != 0:
            buf.append(0)

    def push_str(text: str) -> None:
        raw = text.encode("utf-8")
        buf.extend(struct.pack(">I", len(raw)))
        buf.extend(raw)
        pad()

    def push_attr(name: str, text: str) -> None:
        push_str(name)
        raw = text.encode("utf-8")
        buf.extend(struct.pack(">II", 2, len(raw)))
        buf.extend(raw)
        pad()

    buf.extend(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))
    buf.extend(struct.pack(">II", 10, 3))
    push_str("time")
    buf.extend(struct.pack(">I", len(times)))
    push_str("lat")
    buf.extend(struct.pack(">I", len(lats)))
    push_str("lon")
    buf.extend(struct.pack(">I", len(lons)))

    buf.extend(struct.pack(">II", 12, 3))
    push_attr("source_id", source_id)
    push_attr("experiment_id", experiment_id)
    push_attr("member_id", member_id)

    buf.extend(struct.pack(">II", 11, 4))
    slots: list[int] = []

    push_str("time")
    buf.extend(struct.pack(">IIII", 1, 0, 12, 2))
    push_attr("units", "days since 2000-01-01")
    push_attr("calendar", "standard")
    buf.extend(struct.pack(">II", 6, len(times) * 8))
    slots.append(len(buf))
    buf.extend(struct.pack(">I", 0))

    push_str("lat")
    buf.extend(struct.pack(">IIII", 1, 1, 12, 1))
    push_attr("units", "degrees_north")
    buf.extend(struct.pack(">II", 5, len(lats) * 4))
    slots.append(len(buf))
    buf.extend(struct.pack(">I", 0))

    push_str("lon")
    buf.extend(struct.pack(">IIII", 1, 2, 12, 1))
    push_attr("units", "degrees_east")
    buf.extend(struct.pack(">II", 5, len(lons) * 4))
    slots.append(len(buf))
    buf.extend(struct.pack(">I", 0))

    n_tas = len(times) * len(lats) * len(lons)
    push_str("tas")
    buf.extend(struct.pack(">IIIIII", 3, 0, 1, 2, 12, 2))
    push_attr("standard_name", "air_temperature")
    push_attr("units", "K")
    buf.extend(struct.pack(">II", 5, n_tas * 4))
    slots.append(len(buf))
    buf.extend(struct.pack(">I", 0))

    offsets = [len(buf)]
    for t in times:
        buf.extend(struct.pack(">d", t))
    offsets.append(len(buf))
    for v in lats:
        buf.extend(struct.pack(">f", v))
    offsets.append(len(buf))
    for v in lons:
        buf.extend(struct.pack(">f", v))
    offsets.append(len(buf))
    for i in range(n_tas):
        buf.extend(struct.pack(">f", val_offset + float(i)))

    for slot, off in zip(slots, offsets, strict=True):
        struct.pack_into(">I", buf, slot, off)
    path.write_bytes(bytes(buf))


def test_catalog_lazy_import_isolated() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, netcdfrust.catalog; "
                "assert 'numpy' not in sys.modules; "
                "assert 'xarray' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0


def test_catalog_build_update_query_mfdataset_and_cli(tmp_path: Path) -> None:
    data_dir = tmp_path / "archive"
    data_dir.mkdir()
    db_path = tmp_path / "meta" / "catalog.sqlite"

    f1 = data_dir / "cesm_hist_01.nc"
    f2 = data_dir / "cesm_hist_02.nc"
    f3 = data_dir / "ipsl_ssp_01.nc"
    _write_cf_cdf1(
        f1,
        source_id="CESM2",
        experiment_id="historical",
        member_id="r1i1p1f1",
        times=[0.0, 1.0],
        lats=[-30.0, 30.0],
        lons=[0.0, 90.0],
        val_offset=270.0,
    )
    _write_cf_cdf1(
        f2,
        source_id="CESM2",
        experiment_id="historical",
        member_id="r1i1p1f1",
        times=[2.0, 3.0],
        lats=[-30.0, 30.0],
        lons=[0.0, 90.0],
        val_offset=280.0,
    )
    _write_cf_cdf1(
        f3,
        source_id="IPSL",
        experiment_id="ssp585",
        member_id="r2i1p1f1",
        times=[365.0, 366.0],
        lats=[40.0, 60.0],
        lons=[180.0, 220.0],
        val_offset=290.0,
    )

    with NetcdfCatalog(db_path) as cat:
        summary = cat.build(data_dir, num_threads=2)
        assert summary["scanned"] == 3
        assert summary["total_files"] == 3
        assert not summary["errors"]

        # Verify zero sidecar pollution in the data directory.
        assert sorted(p.name for p in data_dir.iterdir()) == sorted([f1.name, f2.name, f3.name])

        # Verify SQLite WAL mode is enabled at the explicit DB path.
        conn = sqlite3.connect(db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert str(mode).lower() == "wal"

        # Incremental update skips all unchanged files.
        inc = cat.update()
        assert inc["scanned"] == 0
        assert inc["skipped"] == 3
        assert inc["removed"] == 0

        # Query filters (SQL pushdown).
        cesm = cat.query(attrs={"source_id": "CESM2", "experiment_id": "historical"})
        assert cesm == [str(f1), str(f2)]
        assert cat.query(standard_name="air_temperature", format="CLASSIC", limit=2) == [str(f1), str(f2)]
        assert cat.query(time_start="2000-12-01") == [str(f3)]
        assert cat.query(time_end="2000-01-03") == [str(f1), str(f2)]
        assert cat.query(lat_range=(45.0, 55.0), lon_range=(190.0, 200.0)) == [str(f3)]
        assert cat.query(variables=["tas"], where="f.size > ?", params=(0,)) == [str(f1), str(f2), str(f3)]

        # Reject invalid order_by identifiers safely.
        with pytest.raises(ValueError):
            cat.query(order_by="path; DROP TABLE files")

        # Direct handoff to open_mfdataset.
        ds = cat.to_mfdataset(
            {"attrs": {"source_id": "CESM2"}},
            concat_dim="time",
            combine="nested",
            decode_times=False,
        )
        try:
            assert ds.sizes["time"] == 4
            np.testing.assert_allclose(ds["time"].values, np.array([0.0, 1.0, 2.0, 3.0]))
        finally:
            ds.close()

        # Remove a file and verify incremental prune.
        f3.unlink()
        pruned = cat.update()
        assert pruned["removed"] == 1
        assert pruned["skipped"] == 2
        assert pruned["total_files"] == 2

        info = cat.info()
        assert info["file_count"] == 2
        assert info["formats"] == {"CLASSIC": 2}
        assert "tas" in info["variables"]

    # Read-only mode blocks mutations.
    with NetcdfCatalog(db_path, readonly=True) as ro:
        assert len(ro.query()) == 2
        with pytest.raises(PermissionError):
            ro.build(data_dir)

    # CLI subcommands with --json.
    cli_db = tmp_path / "cli_catalog.sqlite"
    b = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "catalog",
            "build",
            str(cli_db),
            str(data_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(b.stdout)["total_files"] == 2

    u = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "catalog", "update", str(cli_db), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(u.stdout)["skipped"] == 2

    q = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "catalog",
            "query",
            str(cli_db),
            "--attr",
            "source_id=CESM2",
            "--var",
            "tas",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(q.stdout) == [str(f1), str(f2)]

    inf = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "catalog", "info", str(cli_db), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(inf.stdout)["file_count"] == 2

    # Multi-root scoped update(dir_a) preserves dir_b entries and roots.
    dir_a = tmp_path / "root_a"
    dir_b = tmp_path / "root_b"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = dir_a / "a1.nc"
    fb = dir_b / "b1.nc"
    _write_cf_cdf1(
        fa,
        source_id="A",
        experiment_id="exp",
        member_id="r1",
        times=[0.0],
        lats=[0.0, 1.0],
        lons=[0.0, 1.0],
    )
    _write_cf_cdf1(
        fb,
        source_id="B",
        experiment_id="exp",
        member_id="r1",
        times=[0.0],
        lats=[0.0, 1.0],
        lons=[0.0, 1.0],
    )
    mr_db = tmp_path / "multi_root.sqlite"
    with NetcdfCatalog(mr_db) as mr:
        mr.build([dir_a, dir_b])
        with pytest.raises(ValueError):
            mr.update(dir_a, num_threads=0)
        fa.unlink()
        upd = mr.update(dir_a)
        assert upd["removed"] == 1
        assert mr.query() == [str(fb)]
        assert mr.info()["roots"] == sorted([str(dir_a), str(dir_b)])
