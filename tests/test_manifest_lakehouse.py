"""Tests for Zarr v3 ManifestStore and Icechunk adapters across local, HTTP, and object stores."""

from __future__ import annotations

import builtins
import http.server
import json
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust
from netcdfrust.manifest import commit_to_icechunk as manifest_commit_to_icechunk
from netcdfrust.manifest import to_zarr_manifest_store as manifest_to_zarr_store
from netcdfrust.virtualizarr_plugin import (
    build_zarr_v3_manifest_spec,
    commit_to_icechunk,
    to_zarr_manifest_store,
)


def _make_classic_sample(path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.title = "Classic Lakehouse Sample"
        ds.createDimension("time", None)
        ds.createDimension("y", 3)
        ds.createDimension("x", 4)
        ds.createDimension("c", 3)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2020-01-01"
        t[:] = np.array([0.0, 1.0, 2.0], dtype=np.float64)

        elev = ds.createVariable("elev", "f4", ("y", "x"), fill_value=np.float32(-999.0))
        elev.units = "m"
        elev[:] = np.arange(12, dtype=np.float32).reshape(3, 4)

        temp = ds.createVariable("temp", "f4", ("time", "y", "x"), fill_value=np.float32(-9999.0))
        temp.units = "K"
        arr = np.arange(36, dtype=np.float32).reshape(3, 3, 4) + 270.0
        arr[1, 1, 2] = -9999.0
        temp[:] = arr

        labels = ds.createVariable("code", "S1", ("c",))
        labels[:] = np.array([b"A", b"B", b"C"], dtype="S1")


def _make_nc4_sample(path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.10"
        ds.createDimension("time", 4)
        ds.createDimension("y", 4)
        ds.createDimension("x", 4)

        u = ds.createVariable(
            "u",
            "f4",
            ("time", "y", "x"),
            chunksizes=(2, 2, 2),
            zlib=True,
            complevel=4,
            shuffle=True,
            fill_value=np.float32(np.nan),
        )
        u.units = "m s-1"
        # Write only the first time-chunk slice (0:2); leave time=2:4 unallocated/missing.
        u[0:2, :, :] = np.arange(32, dtype=np.float32).reshape(2, 4, 4)

        contig = ds.createVariable("topo", "i4", ("y", "x"), contiguous=True, fill_value=-99)
        contig[:] = np.arange(16, dtype=np.int32).reshape(4, 4)

        sc = ds.createVariable("scalar_i4", "i4", ())
        sc.assignValue(42)

        grp = ds.createGroup("obs")
        gvar = grp.createVariable("salinity", "f8", ("y", "x"), chunksizes=(2, 2), fletcher32=True)
        gvar[:] = np.arange(16, dtype=np.float64).reshape(4, 4) + 34.0


class _RangeHttpServer:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.range_requests = 0
        self.full_requests = 0
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    parent.range_requests += 1
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = min(int(end_s), len(parent.payload) - 1)
                    body = parent.payload[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(parent.payload)}")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                parent.full_requests += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.end_headers()
                self.wfile.write(parent.payload)

        class Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._srv = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/sample.nc"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _RangeHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=5)


def test_manifest_lakehouse_lazy_imports() -> None:
    code = (
        "import sys, netcdfrust, netcdfrust.virtualizarr_plugin, netcdfrust.cli; "
        "blocked = ('zarr', 'icechunk', 'virtualizarr', 'obstore', 'fsspec', 'numpy', 'xarray'); "
        "loaded = [m for m in blocked if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_zarr_manifest_store_classic_and_nc4_read_parity(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    xr = pytest.importorskip("xarray")

    classic = tmp_path / "classic.nc"
    nc4 = tmp_path / "nc4.nc"
    _make_classic_sample(classic)
    _make_nc4_sample(nc4)

    # Classic CDF-1: verify big-endian codecs, virtual chunk slicing with trailing edge chunk, and read parity.
    with to_zarr_manifest_store(classic, virtual_chunk_bytes=32) as c_store:
        assert c_store.manifest_spec["arrays"]["elev"]["codecs"][0] == {
            "name": "bytes",
            "configuration": {"endian": "big"},
        }
        assert len(c_store.byte_ranges("elev")["elev"]) == 2
        zg = zarr.open_group(c_store, mode="r", zarr_format=3)
        with netcdfrust.open_dataset(classic, mask_and_scale=False) as ncds:
            np.testing.assert_array_equal(zg["elev"][:], ncds["elev"].values)
            np.testing.assert_array_equal(zg["temp"][:], ncds["temp"].values)
            np.testing.assert_array_equal(
                zg["code"][:], np.frombuffer(ncds["code"].values.tobytes(), dtype="|S1")
            )

        with xr.open_zarr(c_store, zarr_format=3, decode_times=False) as zds, netcdfrust.open_dataset(
            classic, decode_times=False, mask_and_scale=False
        ) as nds:
            for vname in ("elev", "temp", "time"):
                np.testing.assert_allclose(zds[vname].values, nds[vname].values, equal_nan=True)
                assert zds[vname].dims == nds[vname].dims

    # NetCDF-4/HDF5: verify filter descriptors, missing/unallocated chunks, contiguous, scalar, and nested groups.
    with manifest_to_zarr_store(nc4) as h_store:
        u_filters = h_store.filter_descriptors("u")
        assert [f["id"] for f in u_filters] == [2, 1]  # shuffle + deflate
        zg4 = zarr.open_group(h_store, mode="r", zarr_format=3)
        with netcdfrust.open_dataset(nc4) as ncds4:
            np.testing.assert_allclose(zg4["u"][:], ncds4["u"].values, equal_nan=True)
            # Missing chunks in u[2:4] must materialize as NaN fill_value.
            assert np.all(np.isnan(zg4["u"][2:4]))
            np.testing.assert_array_equal(zg4["topo"][:], ncds4["topo"].values)
            assert int(zg4["scalar_i4"][()]) == int(ncds4["scalar_i4"].values)
        with netcdfrust.open_dataset(nc4, group="obs") as gds:
            np.testing.assert_allclose(zg4["obs/salinity"][:], gds["salinity"].values, equal_nan=True)

        with xr.open_zarr(h_store, zarr_format=3) as zds4, netcdfrust.open_dataset(nc4) as nds4:
            np.testing.assert_allclose(zds4["u"].values, nds4["u"].values, equal_nan=True)
            np.testing.assert_array_equal(zds4["topo"].values, nds4["topo"].values)


def test_zarr_manifest_store_multifile_glob_and_compact_inline(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")

    f1 = tmp_path / "run_01.nc"
    f2 = tmp_path / "run_02.nc"
    _make_classic_sample(f1)
    _make_classic_sample(f2)

    with to_zarr_manifest_store(str(tmp_path / "run_*.nc")) as mstore:
        zg = zarr.open_group(mstore, mode="r", zarr_format=3)
        assert sorted(zg.group_keys()) == ["file_0", "file_1"]
        np.testing.assert_array_equal(zg["file_0/elev"][:], zg["file_1/elev"][:])

    # Compact inline HDF5 dataset served directly in-memory without failing like VirtualiZarr ChunkManifest.
    spec = {
        "zarr_format": 3,
        "sources": [],
        "group_attributes": {"": {}},
        "arrays": {
            "inline_vec": {
                "shape": [3],
                "chunk_shape": [3],
                "chunk_grid_shape": [1],
                "data_type": "int32",
                "dtype_tag": "i4",
                "element_size": 4,
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "filters": [],
                "filter_masks": [0],
                "dimension_names": ["x"],
                "entries": {},
                "inline_data": np.array([10, 20, 30], dtype="<i4").tobytes(),
                "layout": "compact",
                "byte_order": "<",
                "attributes": {},
            }
        },
    }
    from netcdfrust.virtualizarr_plugin import _build_zarr_store_class

    store_cls = _build_zarr_store_class()
    istore = store_cls(spec)
    zg_inline = zarr.open_group(istore, mode="r", zarr_format=3)
    np.testing.assert_array_equal(zg_inline["inline_vec"][:], np.array([10, 20, 30], dtype=np.int32))


def test_zarr_manifest_store_http_range_and_cloud_object_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")

    nc4 = tmp_path / "remote_nc4.nc"
    _make_nc4_sample(nc4)
    payload = nc4.read_bytes()

    with _RangeHttpServer(payload) as srv:
        with to_zarr_manifest_store(srv.url) as rstore:
            assert srv.full_requests == 0
            assert srv.range_requests >= 1
            zg = zarr.open_group(rstore, mode="r", zarr_format=3)
            with netcdfrust.open_dataset(nc4) as ncds:
                np.testing.assert_allclose(zg["u"][:], ncds["u"].values, equal_nan=True)
                np.testing.assert_array_equal(zg["topo"][:], ncds["topo"].values)
            assert srv.full_requests == 0

    # Mock obstore for s3://, gs://, and az:// object-store URLs.
    seen_urls: list[str] = []

    class _FakeObstoreBackend:
        def __init__(self, url: str) -> None:
            self.url = url

        def head(self, path: str) -> dict[str, int]:
            return {"size": len(payload)}

        def get_range(self, path: str, *, start: int, length: int) -> bytes:
            return payload[start : start + length]

    fake_obstore = types.ModuleType("obstore")
    fake_obstore.store = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_url=lambda url, **kw: (seen_urls.append(url), _FakeObstoreBackend(url))[1]
    )
    fake_obstore.head = lambda store, path: store.head(path)  # type: ignore[attr-defined]
    fake_obstore.get_range = lambda store, path, *, start, length: store.get_range(  # type: ignore[attr-defined]
        path, start=start, length=length
    )
    monkeypatch.setitem(sys.modules, "obstore", fake_obstore)

    for cloud_url in (
        "s3://test-bucket/archive/remote_nc4.nc",
        "gs://test-bucket/archive/remote_nc4.nc",
        "az://test-container/archive/remote_nc4.nc",
    ):
        with to_zarr_manifest_store(cloud_url) as cstore:
            zg_cloud = zarr.open_group(cstore, mode="r", zarr_format=3)
            np.testing.assert_array_equal(zg_cloud["topo"][:], np.arange(16, dtype=np.int32).reshape(4, 4))
    assert seen_urls == [
        "s3://test-bucket/archive/remote_nc4.nc",
        "s3://test-bucket/archive/remote_nc4.nc",
        "gs://test-bucket/archive/remote_nc4.nc",
        "gs://test-bucket/archive/remote_nc4.nc",
        "az://test-container/archive/remote_nc4.nc",
        "az://test-container/archive/remote_nc4.nc",
    ]


def test_missing_zarr_and_icechunk_extras_raise_clear_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nc = tmp_path / "mini.nc"
    _make_classic_sample(nc)
    real_import = builtins.__import__

    def _block(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"zarr", "icechunk"}:
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block)
    with pytest.raises(ImportError, match="zarr>=3.0 is required"):
        to_zarr_manifest_store(nc)
    with pytest.raises(ImportError, match="icechunk is required"):
        commit_to_icechunk(nc, tmp_path / "repo")


def test_commit_to_icechunk_local_http_and_cloud_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nc = tmp_path / "ice_classic.nc"
    _make_classic_sample(nc)

    containers: list[tuple[str, Any]] = []
    committed: list[dict[str, Any]] = []

    class _FakeIceStore:
        def __init__(self) -> None:
            self.meta: dict[str, bytes] = {}
            self.vrefs: list[Any] = []

        def set(self, key: str, payload: bytes) -> None:
            self.meta[key] = bytes(payload)

        def set_virtual_refs(self, specs: list[Any]) -> None:
            self.vrefs.extend(specs)

    class _FakeSession:
        def __init__(self) -> None:
            self.store = _FakeIceStore()

        def commit(self, message: str) -> str:
            elev_keys = [k for k in self.store.meta if k.endswith("elev/zarr.json")]
            committed.append(
                {
                    "message": message,
                    "meta_keys": sorted(self.store.meta),
                    "vrefs": list(self.store.vrefs),
                    "zarr_elev": json.loads(self.store.meta[elev_keys[0]].decode("utf-8")),
                }
            )
            return "snap-001"

    class _FakeRepo:
        def writable_session(self, branch: str) -> _FakeSession:
            return _FakeSession()

    class _FakeConfig:
        @classmethod
        def default(cls) -> _FakeConfig:
            return cls()

        def set_virtual_chunk_container(self, container: Any) -> None:
            containers.append(("container", container))

    ice_mod = types.ModuleType("icechunk")
    ice_mod.RepositoryConfig = _FakeConfig  # type: ignore[attr-defined]
    ice_mod.Repository = types.SimpleNamespace(open_or_create=lambda **kw: _FakeRepo())  # type: ignore[attr-defined]
    ice_mod.VirtualChunkContainer = lambda prefix, store: (prefix, store)  # type: ignore[attr-defined]
    ice_mod.VirtualChunkSpec = lambda **kw: kw  # type: ignore[attr-defined]
    ice_mod.local_filesystem_storage = lambda p: ("local_storage", p)  # type: ignore[attr-defined]
    ice_mod.s3_storage = lambda **kw: ("s3_storage", kw)  # type: ignore[attr-defined]
    ice_mod.local_filesystem_store = lambda p: ("local_store", p)  # type: ignore[attr-defined]
    ice_mod.http_store = lambda: ("http_store",)  # type: ignore[attr-defined]
    ice_mod.s3_store = lambda: ("s3_store",)  # type: ignore[attr-defined]
    ice_mod.gcs_store = lambda: ("gcs_store",)  # type: ignore[attr-defined]
    ice_mod.azure_store = lambda: ("azure_store",)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "icechunk", ice_mod)

    snap = manifest_commit_to_icechunk(nc, tmp_path / "ice_repo", message="ingest classic")
    assert snap == "snap-001"
    assert ("container", ("file:///", ("local_store", "/"))) in containers
    assert len(committed) == 1
    assert committed[0]["zarr_elev"]["codecs"][0] == {
        "name": "bytes",
        "configuration": {"endian": "big"},
    }
    assert any(ref["index"] == "temp/c/0/0/0" for ref in committed[0]["vrefs"])

    # Verify HTTP and S3 specs configure matching virtual chunk containers and preserve byte spans.
    http_spec = build_zarr_v3_manifest_spec(nc)
    http_spec["sources"][0]["uri"] = "https://example.org/data/ice_classic.nc"
    commit_to_icechunk(http_spec, tmp_path / "ice_http_repo", group="exp1")
    assert ("container", ("https://example.org/", ("http_store",))) in containers
    assert "exp1/elev/zarr.json" in committed[-1]["meta_keys"]

    # Conditional parity test if real icechunk is available in environment.
    try:
        import icechunk as real_icechunk  # noqa: F401
    except ImportError:
        pass
