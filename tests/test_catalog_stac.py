"""Tests for NetcdfCatalog STAC v1.0 Item/Collection, GeoParquet, and Iceberg metadata export."""

from __future__ import annotations

import builtins
import json
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from netcdfrust import NetcdfCatalog


def _write_cf_cdf1(
    path: Path,
    *,
    source_id: str = "CESM2",
    experiment_id: str = "historical",
    times: list[float] | None = None,
    time_units: str | None = "days since 2000-01-01",
    calendar: str | None = "standard",
    lats: list[float] | None = None,
    lons: list[float] | None = None,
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

    dims: list[tuple[str, int]] = []
    if times is not None:
        dims.append(("time", len(times)))
    if lats is not None:
        dims.append(("lat", len(lats)))
    if lons is not None:
        dims.append(("lon", len(lons)))
    if not dims:
        dims.append(("x", 2))

    buf.extend(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))
    buf.extend(struct.pack(">II", 10, len(dims)))
    for dname, dlen in dims:
        push_str(dname)
        buf.extend(struct.pack(">I", dlen))

    buf.extend(struct.pack(">II", 12, 3))
    push_attr("source_id", source_id)
    push_attr("experiment_id", experiment_id)
    push_attr("title", f"{source_id} {experiment_id}")

    var_specs: list[tuple[str, list[int], list[tuple[str, str]], str, list[float]]] = []
    dim_index = {name: i for i, (name, _) in enumerate(dims)}

    if times is not None:
        t_attrs: list[tuple[str, str]] = []
        if time_units is not None:
            t_attrs.append(("units", time_units))
        if calendar is not None:
            t_attrs.append(("calendar", calendar))
        var_specs.append(("time", [dim_index["time"]], t_attrs, "d", times))
    if lats is not None:
        var_specs.append(("lat", [dim_index["lat"]], [("units", "degrees_north")], "f", lats))
    if lons is not None:
        var_specs.append(("lon", [dim_index["lon"]], [("units", "degrees_east")], "f", lons))

    data_dims = [i for i in range(len(dims))]
    n_tas = 1
    for _, dlen in dims:
        n_tas *= dlen
    var_specs.append(
        (
            "tas",
            data_dims,
            [("standard_name", "air_temperature"), ("units", "K")],
            "f",
            [273.15 + float(i) for i in range(n_tas)],
        )
    )

    buf.extend(struct.pack(">II", 11, len(var_specs)))
    slots: list[int] = []
    for vname, vdids, vattrs, tc, vals in var_specs:
        push_str(vname)
        buf.extend(struct.pack(">I", len(vdids)))
        for did in vdids:
            buf.extend(struct.pack(">I", did))
        if vattrs:
            buf.extend(struct.pack(">II", 12, len(vattrs)))
            for ak, av in vattrs:
                push_attr(ak, av)
        else:
            buf.extend(struct.pack(">II", 0, 0))
        nc_type = 6 if tc == "d" else 5
        elem_bytes = 8 if tc == "d" else 4
        buf.extend(struct.pack(">II", nc_type, len(vals) * elem_bytes))
        slots.append(len(buf))
        buf.extend(struct.pack(">I", 0))

    offsets: list[int] = []
    for _, _, _, tc, vals in var_specs:
        offsets.append(len(buf))
        fmt = ">d" if tc == "d" else ">f"
        for v in vals:
            buf.extend(struct.pack(fmt, v))

    for slot, off in zip(slots, offsets, strict=True):
        struct.pack_into(">I", buf, slot, off)
    path.write_bytes(bytes(buf))


def test_catalog_stac_lazy_imports_only_stdlib() -> None:
    code = (
        "import sys, netcdfrust.catalog; "
        "blocked = ('numpy', 'xarray', 'pyarrow', 'pyiceberg', 'pystac'); "
        "loaded = [m for m in blocked if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_catalog_stac_empty_catalog() -> None:
    with NetcdfCatalog(":memory:") as cat:
        col = cat.to_stac_collection(collection_id="empty-archive")
        assert col["type"] == "Collection"
        assert col["stac_version"] == "1.0.0"
        assert col["id"] == "empty-archive"
        assert col["extent"]["spatial"]["bbox"] == [[-180.0, -90.0, 180.0, 90.0]]
        assert col["extent"]["temporal"]["interval"] == [[None, None]]
        assert col["summaries"]["netcdf:file_count"] == 0
        assert col["summaries"]["netcdf:total_bytes"] == 0
        assert cat.to_stac_items() == []
        bundle = cat.to_stac_dict(collection_id="empty-archive")
        assert bundle["collection"]["id"] == "empty-archive"
        assert bundle["items"] == []


def test_catalog_stac_multifile_collection_and_items(tmp_path: Path) -> None:
    f1 = tmp_path / "cesm_01.nc"
    f2 = tmp_path / "cesm_02.nc"
    f3 = tmp_path / "single_ts.nc"
    _write_cf_cdf1(
        f1,
        source_id="CESM2",
        experiment_id="historical",
        times=[0.0, 10.0],
        lats=[-30.0, 30.0],
        lons=[0.0, 90.0],
    )
    _write_cf_cdf1(
        f2,
        source_id="CESM2",
        experiment_id="historical",
        times=[20.0, 30.0],
        lats=[-10.0, 45.0],
        lons=[180.0, 220.0],
    )
    _write_cf_cdf1(
        f3,
        source_id="IPSL",
        experiment_id="ssp585",
        times=[365.0],
        lats=[10.0, 20.0],
        lons=[30.0, 40.0],
    )

    with NetcdfCatalog(tmp_path / "cat.sqlite") as cat:
        cat.build(tmp_path)

        item1 = cat.to_stac_item(f1)
        assert item1["type"] == "Feature"
        assert item1["stac_version"] == "1.0.0"
        assert item1["bbox"] == [0.0, -30.0, 90.0, 30.0]
        assert item1["geometry"]["type"] == "Polygon"
        assert item1["properties"]["datetime"] is None
        assert item1["properties"]["start_datetime"] == "2000-01-01T00:00:00Z"
        assert item1["properties"]["end_datetime"] == "2000-01-11T00:00:00Z"
        assert item1["properties"]["cf:calendar"] == "standard"
        assert item1["properties"]["cf:time_units"] == "days since 2000-01-01"
        assert "tas" in item1["properties"]["cube:variables"]
        assert item1["assets"]["data"]["href"] == f1.resolve().as_uri()
        assert item1["assets"]["data"]["type"] == "application/netcdf"

        # [180, 220] maps cleanly to Western Hemisphere [-180, -140].
        item2 = cat.to_stac_item(f2)
        assert item2["bbox"] == [-180.0, -10.0, -140.0, 45.0]
        assert item2["geometry"]["type"] == "Polygon"

        # Single-timestep dataset populates properties["datetime"] directly.
        item3 = cat.to_stac_item(f3)
        assert item3["properties"]["datetime"] == "2000-12-31T00:00:00Z"
        assert "start_datetime" not in item3["properties"]

        col = cat.to_stac_collection(
            {"attrs": {"source_id": "CESM2"}},
            collection_id="cesm2-hist",
            include_items=True,
        )
        assert col["type"] == "Collection"
        assert col["id"] == "cesm2-hist"
        assert col["extent"]["spatial"]["bbox"] == [[-180.0, -30.0, 90.0, 45.0]]
        assert col["extent"]["temporal"]["interval"] == [
            ["2000-01-01T00:00:00Z", "2000-01-31T00:00:00Z"]
        ]
        assert col["summaries"]["netcdf:file_count"] == 2
        assert col["summaries"]["netcdf:format"] == ["CLASSIC"]
        assert "air_temperature" in col["summaries"]["cf:standard_names"]
        assert len(col["items"]) == 2
        assert sum(1 for lk in col["links"] if lk["rel"] == "item") == 2

        bundle = cat.to_stac_dict(collection_id="all-files")
        assert len(bundle["items"]) == 3
        assert json.loads(json.dumps(bundle))["collection"]["id"] == "all-files"

        with pytest.raises(FileNotFoundError):
            cat.to_stac_item(tmp_path / "missing.nc")


def test_catalog_stac_missing_cf_bounds_and_calendars(tmp_path: Path) -> None:
    timeless = tmp_path / "static_no_bounds.nc"
    noleap = tmp_path / "noleap.nc"
    cal_none = tmp_path / "cal_none.nc"

    _write_cf_cdf1(timeless, times=None, lats=None, lons=None)
    _write_cf_cdf1(
        noleap,
        times=[0.0, 365.0],
        time_units="days since 2001-01-01",
        calendar="noleap",
        lats=[-20.0, 20.0],
        lons=[-50.0, 50.0],
    )
    _write_cf_cdf1(
        cal_none,
        times=[1.0, 2.0],
        time_units="seconds since 2020-01-01",
        calendar="none",
        lats=[0.0, 10.0],
        lons=[0.0, 10.0],
    )

    with NetcdfCatalog(tmp_path / "bounds.sqlite") as cat:
        cat.build(tmp_path)

        st_item = cat.to_stac_item(timeless)
        assert st_item["geometry"] is None
        assert "bbox" not in st_item
        assert st_item["properties"]["datetime"] is None
        assert st_item["properties"]["netcdf:timeless"] is True

        st_mtime = cat.to_stac_item(timeless, fallback_datetime="mtime")
        assert isinstance(st_mtime["properties"]["datetime"], str)
        assert st_mtime["properties"]["datetime"].endswith("Z")

        synthetic_no_mtime = {
            "path": str(timeless),
            "size": 128,
            "format": "CLASSIC",
            "variables": [],
            "global_attrs": {},
        }
        st_synth = cat.to_stac_item(synthetic_no_mtime, fallback_datetime="mtime")
        assert st_synth["properties"]["datetime"] is None
        assert st_synth["properties"]["netcdf:timeless"] is True

        nl_item = cat.to_stac_item(noleap)
        assert nl_item["properties"]["cf:calendar"] == "noleap"
        assert nl_item["properties"]["start_datetime"] == "2001-01-01T00:00:00Z"
        assert nl_item["properties"]["end_datetime"] == "2002-01-01T00:00:00Z"

        none_item = cat.to_stac_item(cal_none)
        assert none_item["properties"]["cf:calendar"] == "none"
        assert none_item["properties"]["cf:time_start_num"] == 1.0
        assert none_item["properties"]["cf:time_end_num"] == 2.0
        assert none_item["properties"]["datetime"] is None


def test_catalog_stac_antimeridian_longitudes(tmp_path: Path) -> None:
    cross1 = tmp_path / "pacific_a.nc"
    cross2 = tmp_path / "pacific_b.nc"
    globe = tmp_path / "global_360.nc"
    _write_cf_cdf1(cross1, times=[0.0], lats=[-15.0, 15.0], lons=[170.0, 200.0])
    _write_cf_cdf1(cross2, times=[1.0], lats=[-20.0, 25.0], lons=[165.0, 205.0])
    _write_cf_cdf1(globe, times=[2.0], lats=[-90.0, 90.0], lons=[0.0, 360.0])

    with NetcdfCatalog(tmp_path / "anti.sqlite") as cat:
        cat.build([cross1, cross2, globe])

        split_item = cat.to_stac_item(cross1, antimeridian_mode="split")
        assert split_item["bbox"] == [170.0, -15.0, -160.0, 15.0]
        assert split_item["geometry"]["type"] == "MultiPolygon"
        assert len(split_item["geometry"]["coordinates"]) == 2

        clamped_item = cat.to_stac_item(cross1, antimeridian_mode="clamp")
        assert clamped_item["bbox"] == [-180.0, -15.0, 180.0, 15.0]
        assert clamped_item["geometry"]["type"] == "Polygon"

        global_item = cat.to_stac_item(globe)
        assert global_item["bbox"] == [-180.0, -90.0, 180.0, 90.0]
        assert global_item["geometry"]["type"] == "Polygon"

        pacific_col = cat.to_stac_collection(
            {"where": "f.path != ?", "params": (str(globe),)},
            antimeridian_mode="split",
        )
        assert pacific_col["extent"]["spatial"]["bbox"] == [[165.0, -20.0, -155.0, 25.0]]


def test_catalog_geoparquet_and_iceberg_lazy_errors_and_mocked_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nc = tmp_path / "sample.nc"
    _write_cf_cdf1(nc, times=[0.0, 1.0], lats=[-10.0, 10.0], lons=[170.0, 190.0])

    with NetcdfCatalog(tmp_path / "meta.sqlite") as cat:
        cat.build(nc)
        rows = cat.to_iceberg_records()
        assert len(rows) == 1
        assert rows[0]["west"] == 170.0
        assert rows[0]["east"] == -170.0
        assert isinstance(rows[0]["geometry_wkb"], bytes)
        assert rows[0]["geometry_wkb"][0] == 1  # little-endian WKB

        real_import = builtins.__import__

        def _block_optional(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.split(".")[0] in {"pyarrow", "pyiceberg"}:
                raise ImportError(f"blocked {name}")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_optional)
        with pytest.raises(ImportError, match="pyarrow is required"):
            cat.to_geoparquet(tmp_path / "out.parquet")
        with pytest.raises(ImportError, match="pyiceberg is required"):
            cat.to_iceberg(object())
        monkeypatch.undo()

        # Mock pyarrow + pyiceberg to test full metadata serialization & atomic writes.
        captured: dict[str, Any] = {}

        class _FakeSchema:
            def __init__(self, fields: list[Any], metadata: dict[bytes, bytes] | None = None) -> None:
                self.fields = fields
                self.metadata = metadata or {}

        class _FakeTable:
            def __init__(self, data: dict[str, Any], schema: _FakeSchema) -> None:
                self.data = data
                self.schema = schema

            def replace_schema_metadata(self, meta: dict[bytes, bytes]) -> _FakeTable:
                return _FakeTable(self.data, _FakeSchema(self.schema.fields, meta))

        pa_mod = types.ModuleType("pyarrow")
        pa_mod.string = lambda: "string"  # type: ignore[attr-defined]
        pa_mod.int64 = lambda: "int64"  # type: ignore[attr-defined]
        pa_mod.float64 = lambda: "float64"  # type: ignore[attr-defined]
        pa_mod.binary = lambda: "binary"  # type: ignore[attr-defined]
        pa_mod.list_ = lambda inner: f"list<{inner}>"  # type: ignore[attr-defined]
        pa_mod.field = lambda name, typ, nullable=True: (name, typ, nullable)  # type: ignore[attr-defined]
        pa_mod.schema = lambda fields: _FakeSchema(fields)  # type: ignore[attr-defined]
        pa_mod.Table = types.SimpleNamespace(from_pydict=lambda d, schema: _FakeTable(d, schema))  # type: ignore[attr-defined]

        pq_mod = types.ModuleType("pyarrow.parquet")

        def _write_table(tbl: _FakeTable, path_str: str, compression: str | None = None) -> None:
            captured["geo_meta"] = json.loads(tbl.schema.metadata[b"geo"].decode("utf-8"))
            captured["compression"] = compression
            Path(path_str).write_bytes(b"PAR1MOCK")

        pq_mod.write_table = _write_table  # type: ignore[attr-defined]
        pa_mod.parquet = pq_mod  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "pyarrow", pa_mod)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq_mod)

        gpq_path = tmp_path / "catalog.parquet"
        res = cat.to_geoparquet(gpq_path)
        assert res["geoparquet"] is True
        assert res["rows_written"] == 1
        assert gpq_path.read_bytes() == b"PAR1MOCK"
        assert captured["geo_meta"]["version"] == "1.0.0"
        assert captured["geo_meta"]["primary_column"] == "geometry"
        assert captured["compression"] == "zstd"

        ice_mod = types.ModuleType("pyiceberg")
        monkeypatch.setitem(sys.modules, "pyiceberg", ice_mod)

        class _FakeIcebergCatalog:
            def __init__(self) -> None:
                self.actions: list[str] = []

            def create_table_if_not_exists(self, name: str, schema: Any) -> _FakeIcebergCatalog:
                self.actions.append(f"create:{name}")
                return self

            def append(self, tbl: Any) -> None:
                self.actions.append(f"append:{len(tbl.data['id'])}")

            def overwrite(self, tbl: Any) -> None:
                self.actions.append(f"overwrite:{len(tbl.data['id'])}")

        ice_cat = _FakeIcebergCatalog()
        cat.to_iceberg(ice_cat, table_name="climate.stac_assets", mode="append")
        cat.to_iceberg(ice_cat, table_name="climate.stac_assets", mode="overwrite")
        assert ice_cat.actions == [
            "create:climate.stac_assets",
            "append:1",
            "create:climate.stac_assets",
            "overwrite:1",
        ]
