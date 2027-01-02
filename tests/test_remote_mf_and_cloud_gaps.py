"""Tests for remote multi-file URLs, VirtualiZarr cloud gaps, NCZarr VLenString,
and remote Zarr v3 sharding_indexed writes.
"""

from __future__ import annotations

import base64
import http.server
import importlib.util
import pathlib
import pickle
import sys
import threading
import types
import zlib
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import NczarrDatasetHandle, NczarrWriterHandle
from netcdfrust.compat import MFDataset
from netcdfrust.remote import RemoteRangeConfig
from netcdfrust.virtualizarr_plugin import (
    NetcdfRustVirtualiZarrParser,
    _build_zarr_store_class,
    _build_zarr_v3_metadata_map,
    _decode_hdf5_lz4,
    _fletcher32_checksum,
    _shuffle_bytes,
    commit_to_icechunk,
)
from netcdfrust.xarray_plugin import _resolve_mf_paths


class _MultiObjectHttpServer:
    """Thread-safe local HTTP/1.1 mock object store supporting HEAD, GET/Range, PUT, DELETE."""

    def __init__(self, initial: dict[str, bytes] | None = None) -> None:
        self.objects: dict[str, bytes] = dict(initial or {})
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _key(self) -> str:
                return self.path.split("?", 1)[0].lstrip("/")

            def _record(self, method: str, key: str, rng: str | None, nbytes: int) -> None:
                with parent._lock:
                    parent.requests.append(
                        {
                            "method": method,
                            "key": key,
                            "range": rng,
                            "bytes": nbytes,
                            "authorization": self.headers.get("Authorization"),
                            "amz_sha256": self.headers.get("x-amz-content-sha256"),
                        }
                    )

            def do_HEAD(self) -> None:
                key = self._key()
                with parent._lock:
                    payload = parent.objects.get(key)
                self._record("HEAD", key, None, 0)
                if payload is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:
                key = self._key()
                with parent._lock:
                    payload = parent.objects.get(key)
                rng = self.headers.get("Range")
                if payload is None:
                    self._record("GET", key, rng, 0)
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].strip()
                    total = len(payload)
                    if spec.startswith("-"):
                        suf = int(spec[1:])
                        start = max(0, total - suf)
                        end = total - 1
                    else:
                        s_str, e_str = spec.split("-", 1)
                        start = int(s_str)
                        end = min(int(e_str), total - 1) if e_str else total - 1
                    chunk = payload[start : end + 1]
                    self._record("GET", key, rng, len(chunk))
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self._record("GET", key, None, len(payload))
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

            def do_PUT(self) -> None:
                key = self._key()
                cl = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(cl) if cl > 0 else b""
                with parent._lock:
                    parent.objects[key] = body
                self._record("PUT", key, None, len(body))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_DELETE(self) -> None:
                key = self._key()
                with parent._lock:
                    parent.objects.pop(key, None)
                self._record("DELETE", key, None, 0)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url(self, key: str) -> str:
        return f"{self.endpoint}/{key.lstrip('/')}"

    def clear_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def __enter__(self) -> _MultiObjectHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _create_hierarchical_nc4_parts(tmp_path: pathlib.Path, n_files: int = 3) -> list[pathlib.Path]:
    import netCDF4

    paths: list[pathlib.Path] = []
    for idx in range(n_files):
        p = tmp_path / f"part_{idx}.nc"
        t_vals = np.arange(idx * 4, (idx + 1) * 4, dtype=np.float64)
        temp_vals = np.arange(idx * 4 * 6 * 8, (idx + 1) * 4 * 6 * 8, dtype=np.float32).reshape(
            4, 6, 8
        ) * np.float32(0.25)
        atm_vals = np.arange(idx * 4 * 6, (idx + 1) * 4 * 6, dtype=np.float32).reshape(4, 6)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as ds:
            ds.title = "remote-mf-part"
            ds.createDimension("time", None)
            ds.createDimension("lat", 6)
            ds.createDimension("lon", 8)
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = "hours since 2020-01-01 00:00:00"
            tv[:] = t_vals
            latv = ds.createVariable("lat", "f4", ("lat",))
            latv[:] = np.linspace(-30.0, 30.0, 6, dtype=np.float32)
            lonv = ds.createVariable("lon", "f4", ("lon",))
            lonv[:] = np.linspace(0.0, 35.0, 8, dtype=np.float32)
            v = ds.createVariable(
                "temp",
                "f4",
                ("time", "lat", "lon"),
                chunksizes=(2, 3, 4),
                zlib=True,
                complevel=2,
            )
            v[:] = temp_vals
            sub = ds.createGroup("atmos")
            sub.createDimension("time", 4)
            sub.createDimension("lat", 6)
            stv = sub.createVariable("time", "f8", ("time",))
            stv[:] = t_vals
            sv = sub.createVariable("wind", "f4", ("time", "lat"), chunksizes=(2, 6), zlib=True)
            sv[:] = atm_vals
        paths.append(p)
    return paths


def test_resolve_mf_paths_preserves_remote_query_urls() -> None:
    url = "https://example.invalid/bucket/file.nc?sas=abc&v=1"
    assert _resolve_mf_paths(url) == [url]
    s3_url = "s3://bucket/dir/part_0.nc"
    assert _resolve_mf_paths(s3_url) == [s3_url]


def test_remote_http_and_signed_s3_open_mfdataset_mfdatatree_and_compat(
    tmp_path: pathlib.Path,
) -> None:
    local_paths = _create_hierarchical_nc4_parts(tmp_path, n_files=3)
    obj_map: dict[str, bytes] = {}
    for p in local_paths:
        raw = p.read_bytes()
        obj_map[f"data/{p.name}"] = raw
        obj_map[f"mybucket/data/{p.name}"] = raw

    with _MultiObjectHttpServer(obj_map) as srv:
        http_urls = [srv.url(f"data/{p.name}") for p in local_paths]
        # Pass out-of-order URLs to verify by_coords sorting over remote URLs.
        shuffled_urls = [http_urls[2], http_urls[0], http_urls[1]]

        local_ds = ncr.open_mfdataset(local_paths, decode_times=False)
        srv.clear_log()
        remote_ds = ncr.open_mfdataset(
            shuffled_urls,
            decode_times=False,
            config=RemoteRangeConfig(block_size=64 * 1024, max_blocks=16),
        )
        np.testing.assert_array_equal(remote_ds["temp"].values, local_ds["temp"].values)
        np.testing.assert_array_equal(remote_ds["time"].values, local_ds["time"].values)
        np.testing.assert_array_equal(remote_ds["lat"].values, local_ds["lat"].values)
        # Verify Range requests were used and bounded (no full GET 200 downloads).
        get_reqs = [r for r in srv.requests if r["method"] == "GET"]
        assert get_reqs
        assert all(r["range"] is not None for r in get_reqs)
        assert len(get_reqs) <= len(local_paths) * 8

        # Verify backend array pickling roundtrip with remote URLs.
        import xarray as xr

        backend_arr = remote_ds["temp"]._variable._data.array
        restored = pickle.loads(pickle.dumps(backend_arr))
        np.testing.assert_array_equal(
            restored[xr.core.indexing.BasicIndexer((slice(0, 5), slice(None), slice(None)))],
            local_ds["temp"].values[:5],
        )

        # Verify open_mfdatatree over remote HTTP URLs matches local DataTree bit-for-bit.
        local_dt = ncr.open_mfdatatree(local_paths, decode_times=False)
        srv.clear_log()
        remote_dt = ncr.open_mfdatatree(
            http_urls,
            decode_times=False,
            config=RemoteRangeConfig(block_size=64 * 1024, max_blocks=16),
        )
        np.testing.assert_array_equal(remote_dt["/"]["temp"].values, local_dt["/"]["temp"].values)
        np.testing.assert_array_equal(remote_dt["/atmos"]["wind"].values, local_dt["/atmos"]["wind"].values)
        dt_gets = [r for r in srv.requests if r["method"] == "GET"]
        assert dt_gets and all(r["range"] is not None for r in dt_gets)

        # Verify compat.MFDataset over remote HTTP URLs matches local MFDataset bit-for-bit.
        with MFDataset(local_paths) as local_mf, MFDataset(http_urls) as remote_mf:
            np.testing.assert_array_equal(remote_mf.variables["temp"][:], local_mf.variables["temp"][:])
            np.testing.assert_array_equal(remote_mf.variables["time"][:], local_mf.variables["time"][:])

        # Verify signed s3:// URLs over custom HTTP endpoint via pure-Rust SigV4 signing.
        s3_urls = [f"s3://mybucket/data/{p.name}" for p in local_paths]
        s3_opts = {
            "endpoint_url": srv.endpoint,
            "path_style": True,
            "region": "us-east-1",
            "access_key_id": "AKIDEXAMPLE",
            "secret_access_key": "SECRETEXAMPLE",
        }
        srv.clear_log()
        s3_ds = ncr.open_mfdataset(s3_urls, decode_times=False, storage_options=s3_opts)
        np.testing.assert_array_equal(s3_ds["temp"].values, local_ds["temp"].values)
        assert srv.requests
        assert all((r["authorization"] or "").startswith("AWS4-HMAC-SHA256 ") for r in srv.requests)


def test_remote_mf_large_files_bounded_head_and_selective_range_bytes(
    tmp_path: pathlib.Path,
) -> None:
    """Files larger than block_size must not deadlock in-process HTTP servers,
    must avoid HandleCache HEAD thrashing across reorder/discovery, and must
    fetch strictly bounded bytes for selective slices.
    """
    n_files = 6
    local_paths: list[pathlib.Path] = []
    objects: dict[str, bytes] = {}
    total_file_bytes = 0
    for idx in range(n_files):
        p = tmp_path / f"large_{idx}.nc"
        t_vals = np.arange(idx * 4, (idx + 1) * 4, dtype="<f8")
        temp_vals = np.arange(4 * 64 * 64, dtype="<f4").reshape(4, 64, 64) * np.float32(0.01) + np.float32(
            idx * 100.0
        )
        temp_vals[0, 0, 0] = np.float32(np.nan)
        pres_vals = temp_vals + np.float32(1000.0)
        q_vals = np.arange(4 * 32 * 32, dtype="<f4").reshape(4, 32, 32) + np.float32(idx)
        with ncr.compat.Dataset(str(p), "w", format="NETCDF4") as ds_w:
            ds_w.createDimension("time", 4)
            ds_w.createDimension("y", 64)
            ds_w.createDimension("x", 64)
            vt = ds_w.createVariable("time", "f8", ("time",))
            vt[:] = t_vals
            vtemp = ds_w.createVariable("temp", "f4", ("time", "y", "x"), chunksizes=(2, 16, 16))
            vtemp[:] = temp_vals
            vpres = ds_w.createVariable("pressure", "f4", ("time", "y", "x"), chunksizes=(2, 16, 16))
            vpres[:] = pres_vals
            grp = ds_w.createGroup("atmos")
            grp.createDimension("time", 4)
            grp.createDimension("ay", 32)
            grp.createDimension("ax", 32)
            gvt = grp.createVariable("time", "f8", ("time",))
            gvt[:] = t_vals
            gvq = grp.createVariable("q", "f4", ("time", "ay", "ax"), chunksizes=(2, 16, 16))
            gvq[:] = q_vals
        raw = p.read_bytes()
        assert len(raw) > 128 * 1024
        local_paths.append(p)
        objects[f"mf/large_{idx}.nc"] = raw
        total_file_bytes += len(raw)

    local_ds = ncr.open_mfdataset([str(p) for p in local_paths], decode_times=False)
    local_tree = ncr.open_mfdatatree([str(p) for p in local_paths], decode_times=False)
    cfg = RemoteRangeConfig(block_size=16384, max_blocks=64, read_timeout=5.0, max_retries=0)

    with _MultiObjectHttpServer(objects) as srv:
        # Unsorted order forces reorder() + coordinate reads over files > block_size.
        urls = [f"{srv.endpoint}/mf/large_{i}.nc?token=secret123" for i in reversed(range(n_files))]
        ds = ncr.open_mfdataset(urls, decode_times=False, config=cfg)
        sub_remote = ds["temp"][:, :16, :16].values
        sub_local = local_ds["temp"][:, :16, :16].values
        np.testing.assert_array_equal(sub_remote, sub_local)

        head_reqs = [r for r in srv.requests if r["method"] == "HEAD"]
        full_gets = [r for r in srv.requests if r["method"] == "GET" and r["range"] is None]
        bytes_fetched = sum(r["bytes"] for r in srv.requests)
        assert not full_gets
        assert len(head_reqs) <= n_files, f"expected <= {n_files} HEADs, got {len(head_reqs)}"
        assert bytes_fetched < int(total_file_bytes * 0.55), (
            f"expected selective slice < 55% of {total_file_bytes} B, fetched {bytes_fetched} B"
        )

        # Remote open_mfdatatree reuses seeded handles across discover_tree_metadata & reads.
        srv.clear_log()
        sorted_urls = [f"{srv.endpoint}/mf/large_{i}.nc?token=secret123" for i in range(n_files)]
        tree = ncr.open_mfdatatree(sorted_urls, decode_times=False, config=cfg)
        np.testing.assert_array_equal(
            tree["/atmos"]["q"][:, :16, :16].values,
            local_tree["/atmos"]["q"][:, :16, :16].values,
        )
        tree_heads = [r for r in srv.requests if r["method"] == "HEAD"]
        tree_full = [r for r in srv.requests if r["method"] == "GET" and r["range"] is None]
        assert not tree_full
        assert len(tree_heads) <= n_files, f"expected <= {n_files} HEADs, got {len(tree_heads)}"

        # Validation: partial S3 creds, invalid retry backoff, and query-stripped error URLs.
        with pytest.raises(ValueError, match="access_key_id"):
            ncr.open_mfdataset(
                ["s3://b/mf/large_0.nc"],
                storage_options={"access_key_id": "ONLY_AK"},
            )
        with pytest.raises(ValueError, match="retry_max_backoff"):
            ncr.open_mfdataset(
                [f"{srv.endpoint}/mf/large_0.nc"],
                config={"retry_base_backoff": 2.0, "retry_max_backoff": 0.5},
            )
        with pytest.raises((OSError, ValueError)) as exc_info:
            ncr.open_mfdataset([f"{srv.endpoint}/mf/missing.nc?X-Amz-Signature=TOPSECRET"])
        assert "TOPSECRET" not in str(exc_info.value)


def test_virtualizarr_compact_inline_and_nonzero_filter_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    has_zarr = importlib.util.find_spec("zarr") is not None

    # Build a synthetic binary file containing 4 chunks for a (2, 2, 4) float32 array
    # with HDF5 filter pipeline [fletcher32 (bit 0), shuffle (bit 1), deflate (bit 2)]:
    #   chunk (0, 0, 0): filter_mask = 0 (all 3 filters applied)
    #   chunk (0, 1, 0): filter_mask = 0b100 (deflate skipped; shuffle + fletcher32 applied)
    #   chunk (1, 0, 0): filter_mask = 0b110 (shuffle & deflate skipped; only fletcher32 applied)
    #   chunk (1, 1, 0): filter_mask = 0b111 (all filters skipped; raw uncompressed bytes)
    ground_truth = np.arange(16, dtype="<f4").reshape(2, 2, 4) * np.float32(1.25)
    c00 = ground_truth[0, 0, :].tobytes()
    c01 = ground_truth[0, 1, :].tobytes()
    c10 = ground_truth[1, 0, :].tobytes()
    c11 = ground_truth[1, 1, :].tobytes()

    def _f32(b: bytes) -> bytes:
        return b + _fletcher32_checksum(b).to_bytes(4, "little")

    blob00 = zlib.compress(_shuffle_bytes(_f32(c00), 4), 4)
    blob01 = _shuffle_bytes(_f32(c01), 4)
    blob10 = _f32(c10)
    blob11 = c11

    raw_file = tmp_path / "mixed_mask.bin"
    blobs = [blob00, blob01, blob10, blob11]
    offsets: list[int] = []
    pos = 0
    with raw_file.open("wb") as fh:
        for b in blobs:
            offsets.append(pos)
            fh.write(b)
            pos += len(b)

    compact_arr = np.array([[10, 20], [30, 40]], dtype="<i4")
    codecs_v3 = [
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "numcodecs.fletcher32", "configuration": {}},
        {"name": "numcodecs.shuffle", "configuration": {"elementsize": 4}},
        {"name": "numcodecs.zlib", "configuration": {"level": 4}},
    ]
    hdf5_filters = [
        {"id": 3, "name": "fletcher32", "client_data": []},
        {"id": 2, "name": "shuffle", "client_data": [4]},
        {"id": 1, "name": "deflate", "client_data": [4]},
    ]
    spec: dict[str, Any] = {
        "zarr_format": 3,
        "sources": [
            {
                "prefix": "",
                "source": str(raw_file),
                "obj_path": None,
                "label": str(raw_file),
                "uri": raw_file.resolve().as_uri(),
                "is_remote": False,
            }
        ],
        "group_attributes": {"": {}},
        "arrays": {
            "masked_var": {
                "shape": [2, 2, 4],
                "chunk_shape": [1, 1, 4],
                "chunk_grid_shape": [2, 2, 1],
                "data_type": "float32",
                "dtype_tag": "f4",
                "element_size": 4,
                "fill_value": "NaN",
                "codecs": codecs_v3,
                "filters": hdf5_filters,
                "filter_masks": [0, 0b100, 0b110, 0b111],
                "dimension_names": ["t", "y", "x"],
                "entries": {
                    (0, 0, 0): {
                        "path": str(raw_file),
                        "offset": offsets[0],
                        "length": len(blob00),
                        "filter_mask": 0,
                    },
                    (0, 1, 0): {
                        "path": str(raw_file),
                        "offset": offsets[1],
                        "length": len(blob01),
                        "filter_mask": 0b100,
                    },
                    (1, 0, 0): {
                        "path": str(raw_file),
                        "offset": offsets[2],
                        "length": len(blob10),
                        "filter_mask": 0b110,
                    },
                    (1, 1, 0): {
                        "path": str(raw_file),
                        "offset": offsets[3],
                        "length": len(blob11),
                        "filter_mask": 0b111,
                    },
                },
                "inline_data": None,
                "layout": "chunked",
                "byte_order": "<",
                "record_stride": None,
                "attributes": {},
            },
            "compact_var": {
                "shape": [2, 2],
                "chunk_shape": [2, 2],
                "chunk_grid_shape": [1, 1],
                "data_type": "int32",
                "dtype_tag": "i4",
                "element_size": 4,
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "filters": [],
                "filter_masks": [],
                "dimension_names": ["r", "c"],
                "entries": {},
                "inline_data": compact_arr.tobytes(),
                "layout": "compact",
                "byte_order": "<",
                "record_stride": None,
                "attributes": {},
            },
            "empty_compact_var": {
                "shape": [0],
                "chunk_shape": [1],
                "chunk_grid_shape": [0],
                "data_type": "float32",
                "dtype_tag": "f4",
                "element_size": 4,
                "fill_value": 0.0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "filters": [],
                "filter_masks": [],
                "dimension_names": ["empty_dim"],
                "entries": {},
                "inline_data": b"",
                "layout": "compact",
                "byte_order": "<",
                "record_stride": None,
                "attributes": {},
            },
        },
    }

    # Verify 0-element compact inline dataset emits no out-of-bounds chunk in metadata map.
    _meta_files, chunk_table = _build_zarr_v3_metadata_map(spec)
    assert not any(k.startswith("empty_compact_var/c") for k in chunk_table)

    # Verify HDF5 FILTER_LZ4 (32004) big-endian framed block decoding.
    lz4_payload = b"ABCD1234EFGH5678"
    hdf5_lz4_uncomp = (
        len(lz4_payload).to_bytes(8, "big")
        + len(lz4_payload).to_bytes(4, "big")
        + len(lz4_payload).to_bytes(4, "big")
        + lz4_payload
    )
    assert _decode_hdf5_lz4(hdf5_lz4_uncomp) == lz4_payload
    if importlib.util.find_spec("numcodecs") is not None:
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        rep = b"hello-hdf5-lz4!" * 32
        nc_blob = bytes(numcodecs.LZ4().encode(rep))
        raw_block = nc_blob[4:]
        hdf5_lz4_comp = (
            len(rep).to_bytes(8, "big")
            + len(rep).to_bytes(4, "big")
            + len(raw_block).to_bytes(4, "big")
            + raw_block
        )
        assert _decode_hdf5_lz4(hdf5_lz4_comp) == rep

    # 1) Zarr v3 ManifestStore reads both compact_var and all filter_mask != 0 chunks bit-exact.
    if has_zarr:
        import zarr

        store_cls = _build_zarr_store_class()
        with store_cls(spec) as zstore:
            root = zarr.open_group(store=zstore, mode="r")
            np.testing.assert_array_equal(root["masked_var"][:], ground_truth)
            np.testing.assert_array_equal(root["compact_var"][:], compact_arr)
            assert root["empty_compact_var"].shape == (0,)

    # 2) Mock Icechunk commit uses virtual refs for filter_mask==0 and inline set() for filter_mask!=0 & compact.
    class _FakeVirtualChunkSpec:
        def __init__(self, *, index: str, location: str, offset: int, length: int) -> None:
            self.index = index
            self.location = location
            self.offset = offset
            self.length = length

    class _FakeIcechunkStore:
        def __init__(self) -> None:
            self.inline: dict[str, bytes] = {}
            self.virtual: list[_FakeVirtualChunkSpec] = []

        def set(self, key: str, value: bytes) -> None:
            self.inline[key] = bytes(value)

        def set_virtual_refs(self, specs: list[_FakeVirtualChunkSpec]) -> None:
            self.virtual.extend(specs)

    class _FakeSession:
        def __init__(self) -> None:
            self.store = _FakeIcechunkStore()
            self.committed: str | None = None

        def commit(self, msg: str) -> str:
            self.committed = msg
            return "snap-1"

    fake_ic = types.ModuleType("icechunk")
    fake_ic.VirtualChunkSpec = _FakeVirtualChunkSpec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "icechunk", fake_ic)

    sess = _FakeSession()
    snap = commit_to_icechunk(spec, sess, message="test-commit")
    assert snap == "snap-1"
    assert [v.index for v in sess.store.virtual] == ["masked_var/c/0/0/0"]
    assert "compact_var/c/0/0" in sess.store.inline
    assert not any(k.startswith("empty_compact_var/c") for k in sess.store.inline)
    assert sess.store.inline["compact_var/c/0/0"] == compact_arr.tobytes()
    for key, expected_raw in [
        ("masked_var/c/0/1/0", c01),
        ("masked_var/c/1/0/0", c10),
        ("masked_var/c/1/1/0", c11),
    ]:
        normalized = sess.store.inline[key]
        # Must match the array's full Zarr v3 codec pipeline [fletcher32, shuffle, zlib].
        assert normalized == zlib.compress(_shuffle_bytes(_f32(expected_raw), 4), 4)

    # 3) NetcdfRustVirtualiZarrParser handles both compact inline and non-zero filter_mask chunks.
    vz_mod = types.ModuleType("virtualizarr")
    manifests_mod = types.ModuleType("virtualizarr.manifests")
    utils_mod = types.ModuleType("virtualizarr.manifests.utils")

    class _ChunkManifest:
        def __init__(self, entries: dict[str, dict[str, Any]], shape: tuple[int, ...]) -> None:
            self.entries = entries
            self.shape = shape

    class _ManifestArray:
        def __init__(self, metadata: Any, chunkmanifest: Any) -> None:
            self.metadata = metadata
            self.chunkmanifest = chunkmanifest

    class _ManifestGroup:
        def __init__(self, arrays: dict[str, Any]) -> None:
            self.arrays = arrays

    class _ManifestStore:
        def __init__(self, group: Any, registry: Any = None) -> None:
            self.group = group

    manifests_mod.ChunkManifest = _ChunkManifest  # type: ignore[attr-defined]
    manifests_mod.ManifestArray = _ManifestArray  # type: ignore[attr-defined]
    manifests_mod.ManifestGroup = _ManifestGroup  # type: ignore[attr-defined]
    manifests_mod.ManifestStore = _ManifestStore  # type: ignore[attr-defined]
    utils_mod.create_v3_array_metadata = lambda **kw: dict(kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "virtualizarr", vz_mod)
    monkeypatch.setitem(sys.modules, "virtualizarr.manifests", manifests_mod)
    monkeypatch.setitem(sys.modules, "virtualizarr.manifests.utils", utils_mod)

    parser = NetcdfRustVirtualiZarrParser()
    monkeypatch.setattr(
        parser,
        "extract_manifest_spec",
        lambda _url: {"path": str(raw_file), "arrays": spec["arrays"], "group_attributes": {"": {}}},
    )
    mstore = parser(raw_file)
    compact_entries = mstore.group.arrays["compact_var"].chunkmanifest.entries
    prefix = "data:application/octet-stream;base64,"
    assert compact_entries["0.0"]["path"].startswith(prefix)
    assert base64.b64decode(compact_entries["0.0"]["path"][len(prefix) :]) == compact_arr.tobytes()
    assert mstore.group.arrays["empty_compact_var"].chunkmanifest.entries == {}
    assert mstore.group.arrays["empty_compact_var"].chunkmanifest.shape == (0,)

    masked_entries = mstore.group.arrays["masked_var"].chunkmanifest.entries
    assert masked_entries["0.0.0"]["path"] == raw_file.resolve().as_uri()
    assert masked_entries["0.1.0"]["path"].startswith(prefix)
    assert base64.b64decode(masked_entries["0.1.0"]["path"][len(prefix) :]) == zlib.compress(
        _shuffle_bytes(_f32(c01), 4), 4
    )


def test_nczarr_vlen_string_python_and_zarr_interop(tmp_path: pathlib.Path) -> None:
    has_zarr = importlib.util.find_spec("zarr") is not None

    expected = np.array(
        [["north", "", "气候-α"], ["south", "west", "east"]],
        dtype=object,
    )
    for fmt in ("nczarr_v2", "zarr_v2", "zarr_v3"):
        store_dir = tmp_path / f"vlen_{fmt}.zarr"
        w = NczarrWriterHandle.create(str(store_dir), format=fmt, consolidate=True)
        w.define_dimension("", "y", 2, False)
        w.define_dimension("", "x", 3, False)
        w.define_variable(
            "",
            "names",
            "string",
            ["y", "x"],
            chunk_shape=[1, 2],
            codecs=[{"name": "zstd", "level": 1}],
        )
        w.write_variable_strings("names", expected.ravel().tolist())
        w.finish()

        h = NczarrDatasetHandle.open_directory(str(store_dir))
        got = h.read_variable("names")
        assert got.shape == (2, 3)
        np.testing.assert_array_equal(got, expected)

        sub = h.read_outer("names", [("s", 0, 2, 1), ("i", 2)])
        np.testing.assert_array_equal(sub, expected[:, 2])

        ch = h.read_chunk("names", [0, 0])
        np.testing.assert_array_equal(ch, expected[0:1, 0:2])

        if fmt == "zarr_v3" and has_zarr:
            import zarr

            zg = zarr.open_group(store=str(store_dir), mode="r")
            np.testing.assert_array_equal(zg["names"][:].astype(object), expected)

    if has_zarr:
        import zarr

        # Verify Rust decodes Zarr v3 string store written by zarr-python.
        py_v3_dir = tmp_path / "py_written_v3.zarr"
        root = zarr.open_group(store=str(py_v3_dir), mode="w", zarr_format=3)
        arr = root.create_array("cities", shape=(3,), chunks=(2,), dtype=str)
        arr[:] = np.array(["Tokyo", "", "Zürich"], dtype=object)
        h_py = NczarrDatasetHandle.open_directory(str(py_v3_dir))
        np.testing.assert_array_equal(
            h_py.read_variable("cities"),
            np.array(["Tokyo", "", "Zürich"], dtype=object),
        )


def test_remote_zarr_v3_sharding_put_and_range_roundtrip() -> None:
    grid = np.arange(8 * 12, dtype="<f4").reshape(8, 12)
    s3_opts = {
        "endpoint_url": "",
        "path_style": True,
        "region": "us-east-1",
        "access_key_id": "AKIDEXAMPLE",
        "secret_access_key": "SECRETEXAMPLE",
    }

    with _MultiObjectHttpServer() as srv:
        s3_opts["endpoint_url"] = srv.endpoint
        target_uri = "s3://zarrbucket/sharded_v3.zarr#mode=zarr"

        w = NczarrWriterHandle.create(
            target_uri,
            format="zarr_v3",
            consolidate=True,
            storage_options=s3_opts,
        )
        w.define_dimension("", "y", 8, False)
        w.define_dimension("", "x", 12, False)
        w.define_variable(
            "",
            "temp",
            "f4",
            ["y", "x"],
            chunk_shape=[4, 4],
            shard_shape=[8, 8],
            shard_index_location="end",
            codecs=[{"name": "bytes", "endian": "little"}],
        )
        w.write_variable("temp", grid.tobytes())
        w.finish()

        put_reqs = [r for r in srv.requests if r["method"] == "PUT"]
        assert put_reqs
        assert any(r["key"].endswith("/zarr.json") for r in put_reqs)
        assert all((r["authorization"] or "").startswith("AWS4-HMAC-SHA256 ") for r in put_reqs)
        assert all(r["amz_sha256"] for r in put_reqs)

        # Open back via signed s3:// URI and read a single inner chunk via HTTP Range requests.
        srv.clear_log()
        h = NczarrDatasetHandle.open_uri(target_uri, storage_options=s3_opts)
        assert h.format == "ZARR_V3"
        srv.clear_log()
        sub = h.read_slice("temp", [(True, 0, 4, 1), (True, 0, 4, 1)])
        np.testing.assert_array_equal(sub, grid[0:4, 0:4])
        range_reqs = [r for r in srv.requests if r["method"] == "GET" and r["range"] is not None]
        assert range_reqs, f"expected Range requests for sharded read, got {srv.requests}"
        assert all((r["authorization"] or "").startswith("AWS4-HMAC-SHA256 ") for r in range_reqs)

        # Full variable readback matches bit-for-bit.
        np.testing.assert_array_equal(h.read_variable("temp"), grid)

        # Verify keys containing spaces/special chars are percent-encoded cleanly over signed S3.
        special_uri = "s3://zarrbucket/special_v3.zarr#mode=zarr"
        ws = NczarrWriterHandle.create(
            special_uri,
            format="zarr_v3",
            consolidate=True,
            storage_options=s3_opts,
        )
        ws.create_group("grp space")
        ws.define_dimension("grp space", "n", 4, False)
        ws.define_variable("grp space", "val#1", "i4", ["n"], chunk_shape=[4])
        expected_special = np.array([10, 20, 30, 40], dtype="<i4")
        ws.write_variable("grp space/val#1", expected_special.tobytes())
        ws.finish()

        assert any("%20" in k and "%23" in k for k in srv.objects), list(srv.objects)
        hs = NczarrDatasetHandle.open_uri(special_uri, storage_options=s3_opts)
        np.testing.assert_array_equal(hs.read_variable("grp space/val#1"), expected_special)


def _has_memory_cached_array(data: Any) -> bool:
    import xarray as xr

    if hasattr(data, "__dask_graph__"):
        return any(
            isinstance(v, xr.core.indexing.MemoryCachedArray) or "MemoryCachedArray" in repr(v)
            for v in data.__dask_graph__().values()
        )
    cur = data
    for _ in range(8):
        if isinstance(cur, xr.core.indexing.MemoryCachedArray):
            return True
        nxt = getattr(cur, "array", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return False


def _write_cf_test_nc4_part(path: pathlib.Path, day_offset: int) -> None:
    ds = ncr.compat.Dataset(path, "w")
    try:
        for grp in (ds, ds.createGroup("sub")):
            grp.createDimension("time", 2)
            grp.createDimension("x", 3)
            grp.createDimension("strlen", 2)

            v_time = grp.createVariable("time", "f8", ("time",))
            v_time.setncattr("units", "days since 2024-01-01")
            v_time[:] = np.array([day_offset, day_offset + 1], dtype=np.float64)

            v_x = grp.createVariable("x", "f8", ("x",))
            v_x[:] = np.array([10.0, 20.0, 30.0], dtype=np.float64)

            v_lead = grp.createVariable("lead", "i4", ("time",))
            v_lead.setncattr("units", "hours")
            v_lead[:] = np.array([6 + day_offset, 12 + day_offset], dtype=np.int32)

            v_aux = grp.createVariable("aux_coord", "f8", ("time",))
            v_aux[:] = np.array([100.0 + day_offset, 101.0 + day_offset], dtype=np.float64)

            v_temp = grp.createVariable("temp", "i2", ("time", "x"), fill_value=np.int16(-9999))
            v_temp.set_auto_maskandscale(False)
            v_temp.setncattr("scale_factor", 0.1)
            v_temp.setncattr("add_offset", 200.0)
            v_temp.setncattr("coordinates", "aux_coord")
            raw_vals = np.array(
                [[100 + day_offset, 110 + day_offset, -9999], [120 + day_offset, 130 + day_offset, 140]],
                dtype=np.int16,
            )
            v_temp[:] = raw_vals

            v_label = grp.createVariable("label", "S1", ("time", "strlen"))
            v_label[:] = np.array([[b"a", b"b"], [b"c", b"d"]], dtype="S1")
    finally:
        ds.close()


def test_decode_cf_and_cache_across_mf_and_hierarchical_readers(tmp_path: pathlib.Path) -> None:
    import xarray as xr

    p0 = tmp_path / "cf_part0.nc"
    p1 = tmp_path / "cf_part1.nc"
    _write_cf_test_nc4_part(p0, day_offset=0)
    _write_cf_test_nc4_part(p1, day_offset=2)
    paths = [p0, p1]

    def _assert_decoded_cf(ds: xr.Dataset, *, expect_cached: bool | None) -> None:
        assert np.issubdtype(ds["time"].dtype, np.datetime64)
        assert np.issubdtype(ds["lead"].dtype, np.timedelta64)
        assert "aux_coord" in ds.coords
        assert ds["label"].dims == ("time",)
        assert np.issubdtype(ds["temp"].dtype, np.floating)
        vals = ds["temp"].to_numpy()
        assert np.isnan(vals[0, 2])
        np.testing.assert_allclose(vals[0, 0], 210.0, atol=1e-6)
        if expect_cached is True:
            assert isinstance(ds["temp"].variable._data, xr.core.indexing.MemoryCachedArray)
        elif expect_cached is False:
            assert not _has_memory_cached_array(ds["temp"].variable._data)

    def _assert_raw_cf(ds: xr.Dataset, *, expect_cached: bool | None) -> None:
        assert not np.issubdtype(ds["time"].dtype, np.datetime64)
        assert not np.issubdtype(ds["lead"].dtype, np.timedelta64)
        assert "aux_coord" in ds.data_vars
        assert "aux_coord" not in ds.coords
        assert ds["label"].dims == ("time", "strlen")
        assert ds["temp"].dtype == np.dtype("int16")
        assert ds["temp"].attrs["scale_factor"] == pytest.approx(0.1)
        vals = ds["temp"].to_numpy()
        assert vals[0, 2] == -9999
        assert vals[0, 0] == 100
        if expect_cached is True:
            assert isinstance(ds["temp"].variable._data, xr.core.indexing.MemoryCachedArray)
        elif expect_cached is False:
            assert not _has_memory_cached_array(ds["temp"].variable._data)

    # 1. open_mfdataset fast path (decode_cf=False/True, cache=False/True)
    with ncr.open_mfdataset(paths, decode_cf=False, decode_timedelta=True, cache=False) as ds_raw:
        _assert_raw_cf(ds_raw, expect_cached=False)

    with ncr.open_mfdataset(paths, decode_cf=True, decode_timedelta=True, cache=True) as ds_cached:
        assert isinstance(ds_cached["temp"].variable._data, xr.core.indexing.MemoryCachedArray)
        assert not isinstance(
            ds_cached["temp"].variable._data.array,
            xr.core.indexing.NumpyIndexingAdapter,
        )
        _assert_decoded_cf(ds_cached, expect_cached=True)

    # 2. open_mfdataset fallback path (combine_via_xarray_fallback via preprocess)
    with ncr.open_mfdataset(
        paths, preprocess=lambda d: d, decode_cf=False, decode_timedelta=True, cache=False
    ) as ds_fb_raw:
        _assert_raw_cf(ds_fb_raw, expect_cached=False)

    with ncr.open_mfdataset(
        paths, preprocess=lambda d: d, decode_cf=True, decode_timedelta=True, cache=True
    ) as ds_fb_cf:
        _assert_decoded_cf(ds_fb_cf, expect_cached=None)

    # 3. PlannedSession.open_mfdataset inherits decode_cf and cache automatically
    with ncr.PlannedSession() as sess:
        with sess.open_mfdataset(paths, decode_cf=False, decode_timedelta=True, cache=False) as ds_sess_raw:
            _assert_raw_cf(ds_sess_raw, expect_cached=False)
        with sess.open_mfdataset(paths, decode_cf=True, decode_timedelta=True, cache=True) as ds_sess_cached:
            _assert_decoded_cf(ds_sess_cached, expect_cached=True)

    # 4. open_groups_as_dict and open_datatree
    groups_raw = ncr.open_groups_as_dict(p0, decode_cf=False, decode_timedelta=True, cache=False)
    try:
        _assert_raw_cf(groups_raw["/"], expect_cached=False)
        _assert_raw_cf(groups_raw["/sub"], expect_cached=False)
    finally:
        for ds in groups_raw.values():
            ds.close()

    groups_cached = ncr.open_groups_as_dict(p0, decode_cf=True, decode_timedelta=True, cache=True)
    try:
        _assert_decoded_cf(groups_cached["/"], expect_cached=True)
        _assert_decoded_cf(groups_cached["/sub"], expect_cached=True)
    finally:
        for ds in groups_cached.values():
            ds.close()

    with ncr.open_datatree(p0, decode_cf=False, decode_timedelta=True, cache=False) as dt_raw:
        _assert_raw_cf(dt_raw.dataset, expect_cached=False)
        _assert_raw_cf(dt_raw["sub"].dataset, expect_cached=False)

    with ncr.open_datatree(p0, decode_cf=True, decode_timedelta=True, cache=True) as dt_cached:
        _assert_decoded_cf(dt_cached.dataset, expect_cached=True)
        _assert_decoded_cf(dt_cached["sub"].dataset, expect_cached=True)

    # 5. open_mfdatatree (unchunked + dask_fusion with decode_cf=False)
    with ncr.open_mfdatatree(paths, decode_cf=False, decode_timedelta=True, cache=False) as mfdt_raw:
        _assert_raw_cf(mfdt_raw.dataset, expect_cached=False)
        _assert_raw_cf(mfdt_raw["sub"].dataset, expect_cached=False)

    with ncr.open_mfdatatree(paths, decode_cf=True, decode_timedelta=True, cache=True) as mfdt_cached:
        _assert_decoded_cf(mfdt_cached.dataset, expect_cached=True)
        _assert_decoded_cf(mfdt_cached["sub"].dataset, expect_cached=True)

    # 6. Chunks disable MemoryCachedArray even when cache=True, and dask_fusion honors decode_cf=False
    pytest.importorskip("dask")
    for cache_opt in (None, True):
        with ncr.open_mfdataset(paths, chunks={"time": 2}, cache=cache_opt) as ds_chunked:
            assert ds_chunked["temp"].chunks is not None
            assert not _has_memory_cached_array(ds_chunked["temp"].variable._data)
        with ncr.open_mfdatatree(paths, chunks={"time": 2}, cache=cache_opt) as dt_chunked:
            assert dt_chunked["sub"].dataset["temp"].chunks is not None
            assert not _has_memory_cached_array(dt_chunked["sub"].dataset["temp"].variable._data)

    with ncr.open_mfdatatree(
        [p0],
        chunks={"time": 1},
        dask_fusion=True,
        decode_cf=False,
        cache=True,
    ) as dt_fused_raw:
        sub_ds = dt_fused_raw["sub"].dataset
        assert sub_ds["label"].dims == ("time", "strlen")
        assert sub_ds["temp"].chunks is not None
        assert not _has_memory_cached_array(sub_ds["temp"].variable._data)
        assert sub_ds["temp"].dtype == np.dtype("int16")

    # 7. Remote HTTP multi-file fixture with decode_cf and cache
    with _MultiObjectHttpServer({"cf0.nc": p0.read_bytes(), "cf1.nc": p1.read_bytes()}) as srv:
        urls = [f"{srv.endpoint}/cf0.nc", f"{srv.endpoint}/cf1.nc"]
        with ncr.open_mfdataset(urls, decode_cf=False, decode_timedelta=True, cache=False) as ds_rem_raw:
            _assert_raw_cf(ds_rem_raw, expect_cached=False)
        with ncr.open_mfdataset(urls, decode_cf=True, decode_timedelta=True, cache=True) as ds_rem_cached:
            _assert_decoded_cf(ds_rem_cached, expect_cached=True)
