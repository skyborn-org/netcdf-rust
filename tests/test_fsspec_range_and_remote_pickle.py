"""Tests for fsspec byte-range adapters, seekable stream adapters, xarray storage_options/config,
and picklable remote/NCZarr/archive/fsspec xarray stores and backend arrays.
"""

from __future__ import annotations

import gzip
import http.server
import io
import pathlib
import pickle
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import NczarrWriterHandle
from netcdfrust.dataset import open_handle
from netcdfrust.remote import RemoteRangeConfig, is_fsspec_open_file, open_remote
from netcdfrust.xarray_plugin import (
    NetcdfRustBackendArray,
    NetcdfRustBackendEntrypoint,
    NetcdfRustDataStore,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _fixture(rel: str) -> pathlib.Path:
    path = REPO_ROOT / rel
    if not path.exists():
        pytest.skip(f"fixture {rel} not found")
    return path


def _unwrap_backend_array(var: xr.Variable) -> NetcdfRustBackendArray:
    data: Any = var._data
    while hasattr(data, "array"):
        data = data.array
    assert isinstance(data, NetcdfRustBackendArray)
    return data


class _PicklableMockFs:
    """Module-level picklable mock fsspec filesystem recording bounded cat_file calls."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self._files = dict(files)
        self.cat_calls: list[tuple[str, int, int]] = []
        self.info_calls: list[str] = []

    def info(self, path: str) -> dict[str, Any]:
        self.info_calls.append(path)
        return {"name": path, "size": len(self._files[path]), "type": "file"}

    def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
        data = self._files[path]
        s = 0 if start is None else int(start)
        e = len(data) if end is None else int(end)
        self.cat_calls.append((path, s, e))
        return data[s:e]


class _MockFsspecOpenFile:
    """Mock fsspec AbstractBufferedFile that forbids full-file .read() calls."""

    def __init__(self, fs: _PicklableMockFs, path: str, *, include_size: bool = True) -> None:
        self.fs = fs
        self.path = path
        if include_size:
            self.size = len(fs._files[path])
        self._pos = 0
        self.read_calls = 0

    def tell(self) -> int:
        return self._pos

    def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = pos
        elif whence == io.SEEK_CUR:
            self._pos += pos
        elif whence == io.SEEK_END:
            self._pos = len(self.fs._files[self.path]) + pos
        return self._pos

    def read(self, length: int = -1) -> bytes:
        self.read_calls += 1
        raise AssertionError(f"Full or direct .read({length!r}) must not be called on fsspec open files")


class _BoundedSeekableStream:
    """Generic seekable binary file-like object (not BytesIO, no .fs/.path) forbidding full .read()."""

    def __init__(self, payload: bytes, *, prefix: bytes = b"") -> None:
        self._buf = prefix + payload
        self._pos = len(prefix)
        self.bounded_reads: list[tuple[int, int]] = []
        self.full_read_calls = 0
        self._active = 0
        self.concurrent_violation = False

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = len(self._buf) + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if new_pos < 0:
            raise OSError("negative seek")
        self._pos = new_pos
        return self._pos

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            self.full_read_calls += 1
            raise AssertionError("Unbounded .read() must not be called on seekable binary stream")
        if size == 0:
            return b""
        if self._active > 0:
            self.concurrent_violation = True
        self._active += 1
        try:
            start = self._pos
            end = min(len(self._buf), start + size)
            self._pos = end
            self.bounded_reads.append((start, end - start))
            return self._buf[start:end]
        finally:
            self._active -= 1


class _NonSeekableStream:
    """Non-seekable binary stream that must fall back to from_bytes."""

    def __init__(self, payload: bytes) -> None:
        self._bio = io.BytesIO(payload)

    def seekable(self) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        return self._bio.read(size)


class _HeaderInspectRangeServer:
    """Local HTTP/1.1 range server that records request headers and byte-range counts."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.head_count = 0
        self.get_count = 0
        self.seen_headers: list[dict[str, str]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _record_headers(self) -> None:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.seen_headers.append(hdrs)

            def do_HEAD(self) -> None:
                self._record_headers()
                with parent._lock:
                    parent.head_count += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:
                self._record_headers()
                with parent._lock:
                    parent.get_count += 1
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = min(int(end_s), len(parent.payload) - 1)
                    chunk = parent.payload[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(parent.payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(parent.payload)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def url(self, name: str = "dataset.nc") -> str:
        return f"http://127.0.0.1:{self.port}/{name}"

    def __enter__(self) -> _HeaderInspectRangeServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _make_nczarr_store(path: pathlib.Path) -> np.ndarray:
    arr = np.arange(24, dtype="<f4").reshape(4, 6)
    w = NczarrWriterHandle.create(str(path), format="nczarr_v2", consolidate=True)
    w.define_dimension("", "y", 4)
    w.define_dimension("", "x", 6)
    w.define_variable("", "temp", "<f4", ["y", "x"], chunk_shape=[2, 3])
    w.write_variable("temp", arr.tobytes())
    w.finish()
    return arr


def _assert_ds_equal(local_ds: xr.Dataset, other_ds: xr.Dataset) -> None:
    assert list(local_ds.data_vars) == list(other_ds.data_vars)
    for name in local_ds.data_vars:
        expected = local_ds[name].values
        actual = other_ds[name].values
        if expected.dtype.kind == "f":
            assert np.array_equal(expected, actual, equal_nan=True)
        else:
            assert np.array_equal(expected, actual)


def test_mock_fsspec_open_file_uses_cat_file_and_preserves_cursor() -> None:
    path = _fixture("testdata/netcdf4/nc4_compressed.nc")
    payload = path.read_bytes()
    fs = _PicklableMockFs({"bucket/nc4_compressed.nc": payload})
    mock_file = _MockFsspecOpenFile(fs, "bucket/nc4_compressed.nc")
    mock_file.seek(17)

    assert is_fsspec_open_file(mock_file) is True
    assert NetcdfRustBackendEntrypoint().guess_can_open(mock_file) is True
    assert mock_file.tell() == 17
    assert mock_file.read_calls == 0

    handle, source_path = open_handle(mock_file, config=RemoteRangeConfig(block_size=1024, max_blocks=16))
    assert source_path is None
    assert handle.format == "NETCDF4"
    assert mock_file.read_calls == 0
    assert mock_file.tell() == 17
    assert len(fs.cat_calls) >= 1

    remote_handle = open_remote(mock_file, config={"block_size": 1024, "max_blocks": 16})
    assert remote_handle.format == "NETCDF4"
    assert mock_file.read_calls == 0

    with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
        with xr.open_dataset(
            mock_file,
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
            config=RemoteRangeConfig(block_size=1024, max_blocks=16),
        ) as remote_ds:
            _assert_ds_equal(local_ds, remote_ds)

    assert mock_file.read_calls == 0
    assert mock_file.tell() == 17
    assert all(end - start <= len(payload) for _p, start, end in fs.cat_calls)


def test_real_fsspec_memory_and_local_open_files_and_openfile_wrapper() -> None:
    fsspec = pytest.importorskip("fsspec")
    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()

    mem_fs = fsspec.filesystem("memory")
    mem_path = "/netcdfrust_fsspec_test/nc4_basic.nc"
    mem_fs.pipe(mem_path, payload)

    with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
        # 1. fsspec.core.OpenFile wrapper (not yet entered with `with`)
        open_file_wrapper = fsspec.open(f"memory://{mem_path}", "rb")
        assert is_fsspec_open_file(open_file_wrapper) is True
        assert NetcdfRustBackendEntrypoint().guess_can_open(open_file_wrapper) is True
        with xr.open_dataset(
            open_file_wrapper,
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
        ) as ds_wrapper:
            _assert_ds_equal(local_ds, ds_wrapper)

        # 2. Opened MemoryFile (subclasses io.BytesIO, must still be detected as fsspec)
        with mem_fs.open(mem_path, "rb") as mem_f:
            mem_f.seek(9)
            assert is_fsspec_open_file(mem_f) is True
            with xr.open_dataset(
                mem_f,
                engine="netcdfrust",
                mask_and_scale=False,
                decode_times=False,
            ) as ds_mem:
                _assert_ds_equal(local_ds, ds_mem)
            assert mem_f.tell() == 9

        # 3. Local fsspec open file
        with fsspec.open(str(path), "rb") as local_f:
            assert is_fsspec_open_file(local_f) is True
            with xr.open_dataset(
                local_f,
                engine="netcdfrust",
                mask_and_scale=False,
                decode_times=False,
            ) as ds_local_fs:
                _assert_ds_equal(local_ds, ds_local_fs)


def test_generic_seekable_binary_stream_uses_locked_range_adapter() -> None:
    path = _fixture("testdata/netcdf4/nc4_compressed.nc")
    payload = path.read_bytes()
    stream = _BoundedSeekableStream(payload, prefix=b"HEADER_PREFIX")
    initial_pos = stream.tell()

    assert is_fsspec_open_file(stream) is False
    assert NetcdfRustBackendEntrypoint().guess_can_open(stream) is True
    assert stream.tell() == initial_pos

    with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
        with xr.open_dataset(
            stream,
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
            config=RemoteRangeConfig(block_size=1024, max_blocks=16),
        ) as stream_ds:
            var_names = list(local_ds.data_vars)
            assert len(var_names) >= 1

            # Concurrent reads across threads must stay serialized by the stream adapter lock.
            def _read_var(vname: str) -> np.ndarray:
                return stream_ds[vname].values

            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_read_var, var_names[i % len(var_names)]) for i in range(8)]
                results = [f.result() for f in futs]

            for i, arr in enumerate(results):
                expected = local_ds[var_names[i % len(var_names)]].values
                if expected.dtype.kind == "f":
                    assert np.array_equal(expected, arr, equal_nan=True)
                else:
                    assert np.array_equal(expected, arr)

    assert stream.full_read_calls == 0
    assert len(stream.bounded_reads) >= 1
    assert stream.concurrent_violation is False
    assert stream.tell() == initial_pos


def test_bytesio_non_seekable_and_text_streams_preserve_contracts() -> None:
    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()

    with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
        with xr.open_dataset(
            io.BytesIO(payload),
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
        ) as bio_ds:
            _assert_ds_equal(local_ds, bio_ds)

        with xr.open_dataset(
            _NonSeekableStream(payload),
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
        ) as non_seek_ds:
            _assert_ds_equal(local_ds, non_seek_ds)

    with pytest.raises(TypeError, match="binary mode"):
        open_handle(io.StringIO("not binary"))


def test_xarray_entrypoint_forwards_storage_options_and_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = NetcdfRustBackendEntrypoint.open_dataset_parameters
    assert "storage_options" in params
    assert "config" in params

    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()
    secret_token = "super-secret-bearer-token-999"
    storage_opts = {"headers": {"X-Auth-Token": secret_token}}
    cfg = RemoteRangeConfig(block_size=1024, max_blocks=16)

    with _HeaderInspectRangeServer(payload) as srv:
        url = srv.url("nc4_basic.nc")
        with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
            with xr.open_dataset(
                url,
                engine="netcdfrust",
                mask_and_scale=False,
                decode_times=False,
                storage_options=storage_opts,
                config=cfg,
            ) as remote_ds:
                _assert_ds_equal(local_ds, remote_ds)

            groups = netcdfrust.open_groups_as_dict(
                url,
                mask_and_scale=False,
                decode_times=False,
                storage_options=storage_opts,
                config=cfg,
            )
            try:
                assert "/" in groups
                _assert_ds_equal(local_ds, groups["/"])
            finally:
                for ds in groups.values():
                    ds.close()

            dt = netcdfrust.open_datatree(
                url,
                mask_and_scale=False,
                decode_times=False,
                storage_options=storage_opts,
                config=cfg,
            )
            try:
                _assert_ds_equal(local_ds, dt.to_dataset())
            finally:
                dt.close()

        assert any(h.get("x-auth-token") == secret_token for h in srv.seen_headers)

    # Verify NCZarr URI forwarding of storage_options and config
    import netcdfrust.remote as remote_mod

    captured: dict[str, Any] = {}
    real_open_nczarr = remote_mod.open_nczarr

    def spy_open_nczarr(uri_or_path: Any, **kwargs: Any) -> Any:
        captured["uri"] = uri_or_path
        captured["storage_options"] = kwargs.get("storage_options")
        captured["config"] = kwargs.get("config")
        return real_open_nczarr(uri_or_path, **kwargs)

    monkeypatch.setattr(remote_mod, "open_nczarr", spy_open_nczarr)
    nczarr_dir = tmp_path / "sample.zarr"
    expected_zarr = _make_nczarr_store(nczarr_dir)
    with xr.open_dataset(
        nczarr_dir,
        engine="netcdfrust",
        mask_and_scale=False,
        decode_times=False,
        storage_options={"anon": True},
        config={"read_timeout": 12.5},
    ) as zarr_ds:
        np.testing.assert_array_equal(zarr_ds["temp"].values, expected_zarr)
    assert captured["storage_options"] == {"anon": True}
    assert captured["config"] == {"read_timeout": 12.5}


def test_pickle_remote_http_url_lazy_reopen_and_dask() -> None:
    pytest.importorskip("dask")
    path = _fixture("testdata/netcdf4/nc4_compressed.nc")
    payload = path.read_bytes()
    storage_opts = {"headers": {"X-Worker-Header": "worker-ok"}}
    cfg = RemoteRangeConfig(block_size=1024, max_blocks=16)

    with _HeaderInspectRangeServer(payload) as srv:
        url = srv.url("nc4_compressed.nc")
        with xr.open_dataset(path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
            with xr.open_dataset(
                url,
                engine="netcdfrust",
                mask_and_scale=False,
                decode_times=False,
                storage_options=storage_opts,
                config=cfg,
            ) as remote_ds:
                var_name = next(iter(remote_ds.data_vars))
                expected = local_ds[var_name].values
                backend_arr = _unwrap_backend_array(remote_ds[var_name].variable)

                # Pickling & unpickling must not open a network handle eagerly.
                requests_before = srv.head_count + srv.get_count
                restored_arr = pickle.loads(pickle.dumps(backend_arr))
                assert restored_arr.datastore._pinned_handle is None
                assert srv.head_count + srv.get_count == requests_before

                # First slice read reopens lazily and returns exact values.
                full_key = tuple(slice(None) for _ in expected.shape)
                actual = restored_arr._getitem(full_key)
                if expected.dtype.kind == "f":
                    assert np.array_equal(expected, actual, equal_nan=True)
                else:
                    assert np.array_equal(expected, actual)
                assert restored_arr.datastore._pinned_handle is not None

                # Store itself is also picklable.
                restored_store = pickle.loads(pickle.dumps(backend_arr.datastore))
                assert restored_store._pinned_handle is None
                assert restored_store._require_handle() is not None
                restored_store.close()

            # Dask chunked compute over remote URL
            with xr.open_dataset(
                url,
                engine="netcdfrust",
                chunks={},
                mask_and_scale=False,
                decode_times=False,
                storage_options=storage_opts,
                config=cfg,
            ) as dask_ds:
                computed = dask_ds.compute()
                _assert_ds_equal(local_ds, computed)


def test_pickle_nczarr_archive_and_fsspec_lazy_reopen(tmp_path: pathlib.Path) -> None:
    # 1. NCZarr URI
    nczarr_dir = tmp_path / "pickle_sample.zarr"
    z_expected = _make_nczarr_store(nczarr_dir)
    with xr.open_dataset(
        nczarr_dir,
        engine="netcdfrust",
        mask_and_scale=False,
        decode_times=False,
    ) as zarr_ds:
        z_arr = _unwrap_backend_array(zarr_ds["temp"].variable)
        z_restored = pickle.loads(pickle.dumps(z_arr))
        assert z_restored.datastore._pinned_handle is None
        z_actual = z_restored._getitem((slice(None), slice(None)))
        np.testing.assert_array_equal(z_actual, z_expected)

    # 2. Archive member specs (.nc.gz and .tar::member.nc)
    nc_path = _fixture("testdata/netcdf4/nc4_basic.nc")
    nc_bytes = nc_path.read_bytes()
    gz_path = tmp_path / "sample.nc.gz"
    gz_path.write_bytes(gzip.compress(nc_bytes))
    tar_path = tmp_path / "bundle.tar"
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo("inner/sample.nc")
        info.size = len(nc_bytes)
        tf.addfile(info, io.BytesIO(nc_bytes))

    with xr.open_dataset(nc_path, engine="netcdfrust", mask_and_scale=False, decode_times=False) as local_ds:
        vname = next(iter(local_ds.data_vars))
        expected = local_ds[vname].values
        full_key = tuple(slice(None) for _ in expected.shape)

        for spec in (gz_path, f"{tar_path}::inner/sample.nc"):
            with xr.open_dataset(
                spec, engine="netcdfrust", mask_and_scale=False, decode_times=False
            ) as arc_ds:
                arc_arr = _unwrap_backend_array(arc_ds[vname].variable)
                arc_restored = pickle.loads(pickle.dumps(arc_arr))
                assert arc_restored.datastore._pinned_handle is None
                actual = arc_restored._getitem(full_key)
                if expected.dtype.kind == "f":
                    assert np.array_equal(expected, actual, equal_nan=True)
                else:
                    assert np.array_equal(expected, actual)

        # 3. Picklable fsspec open file
        fs = _PicklableMockFs({"bucket/sample.nc": nc_bytes})
        mock_f = _MockFsspecOpenFile(fs, "bucket/sample.nc")
        with xr.open_dataset(
            mock_f,
            engine="netcdfrust",
            mask_and_scale=False,
            decode_times=False,
            config=RemoteRangeConfig(block_size=1024, max_blocks=16),
        ) as fs_ds:
            fs_arr = _unwrap_backend_array(fs_ds[vname].variable)
            fs_restored = pickle.loads(pickle.dumps(fs_arr))
            assert fs_restored.datastore._pinned_handle is None
            actual = fs_restored._getitem(full_key)
            if expected.dtype.kind == "f":
                assert np.array_equal(expected, actual, equal_nan=True)
            else:
                assert np.array_equal(expected, actual)
            assert mock_f.read_calls == 0


def test_pickle_in_memory_and_custom_readers_raise_typeerror() -> None:
    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()

    class CustomRangeReader:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.total_len = len(data)

        def read_range(self, offset: int, length: int) -> bytes:
            return self._data[offset : offset + length]

    sources: list[Any] = [
        payload,
        io.BytesIO(payload),
        _BoundedSeekableStream(payload),
        CustomRangeReader(payload),
    ]
    for src in sources:
        with xr.open_dataset(src, engine="netcdfrust", mask_and_scale=False, decode_times=False) as ds:
            vname = next(iter(ds.data_vars))
            arr = _unwrap_backend_array(ds[vname].variable)
            with pytest.raises(TypeError, match="Cannot pickle NetcdfRustBackendArray"):
                pickle.dumps(arr)
            with pytest.raises(TypeError, match="Cannot pickle NetcdfRustDataStore"):
                pickle.dumps(arr.datastore)


def test_storage_options_secrets_not_exposed_in_errors_or_repr() -> None:
    secret = "aws-secret-key-do-not-leak-xyz"
    with pytest.raises(TypeError) as exc_info:
        open_remote("http://127.0.0.1:1/test.nc", storage_options=secret)  # type: ignore[arg-type]
    assert secret not in str(exc_info.value)

    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    with _HeaderInspectRangeServer(path.read_bytes()) as srv:
        store = NetcdfRustDataStore(
            srv.url("nc4_basic.nc"),
            storage_options={"headers": {"Authorization": f"Bearer {secret}"}},
        )
        try:
            assert secret not in repr(store)
        finally:
            store.close()
