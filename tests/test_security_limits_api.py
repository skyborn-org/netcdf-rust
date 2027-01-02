"""API, xarray, remote, NCZarr, DAP, and CLI contract tests for SecurityLimits."""

from __future__ import annotations

import http.server
import pickle
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
import netcdfx
from netcdfrust import (
    DapDatasetHandle,
    MfNcStore,
    NcFileHandle,
    NczarrDatasetHandle,
    NczarrWriterHandle,
    ResourceLimitError,
    SecurityLimits,
    cli,
    compat,
    compare_netcdf,
    concat_netcdf,
    convert_netcdf_kind,
    dump_cdl,
    lint_cf,
    open_dataset,
    open_datatree,
    open_groups_as_dict,
    open_mfdataset,
    open_mfdatatree,
    profile_netcdf_read,
    rechunk_netcdf,
    recover_file,
    scan_file,
    subset_netcdf,
    transpose_netcdf,
)
from netcdfrust.ops import repack_netcdf, validate_netcdf
from netcdfrust.remote import open_dap, open_nczarr, open_remote
from netcdfrust.xarray_plugin import NetcdfRustDataStore, clear_file_cache


def _write_simple_file(path: Path, values: np.ndarray | None = None, *, time_len: int = 2) -> Path:
    data = values if values is not None else np.arange(time_len * 4, dtype="<f4").reshape(time_len, 4)
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("time", data.shape[0])
        ds.createDimension("x", data.shape[1])
        t = ds.createVariable("time", "f8", ("time",))
        t[:] = np.arange(data.shape[0], dtype="<f8")
        t.units = "days since 2020-01-01"
        v = ds.createVariable("temp", "f4", ("time", "x"), chunksizes=(1, data.shape[1]))
        v[:] = data
        v.units = "K"
        ds.title = "legitimate sample"
    return path


def _write_deep_nested_file(path: Path, depth: int = 20) -> Path:
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("x", 2)
        v_root = ds.createVariable("root_v", "i4", ("x",))
        v_root[:] = np.array([1, 2], dtype="<i4")
        grp: Any = ds
        for idx in range(depth):
            grp = grp.createGroup(f"g{idx}")
        grp.createDimension("y", 2)
        leaf = grp.createVariable("leaf", "i4", ("y",))
        leaf[:] = np.array([3, 4], dtype="<i4")
    return path


def _write_zip_bomb_file(path: Path, n_elems: int = 16384) -> Path:
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("n", n_elems)
        v = ds.createVariable(
            "zeros",
            "i4",
            ("n",),
            zlib=True,
            complevel=9,
            chunksizes=(n_elems,),
        )
        v[:] = np.zeros(n_elems, dtype="<i4")
    return path


def _write_dense_attrs_file(path: Path, n_attrs: int = 16) -> Path:
    with compat.Dataset(path, "w") as ds:
        for idx in range(n_attrs):
            setattr(ds, f"a{idx}", idx)
        ds.createDimension("x", 2)
        v = ds.createVariable("x", "i4", ("x",))
        v[:] = np.array([0, 1], dtype="<i4")
    return path


class _RangeHttpServer:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _RangeHttpServer:
        payload = self.payload

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def do_HEAD(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else len(payload) - 1
                    end = min(end, len(payload) - 1)
                    body = payload[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/file.nc"


class _SimpleDap2Server:
    def __init__(self, n: int = 8) -> None:
        self.n = n
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _SimpleDap2Server:
        n = self.n
        dds = (f"Dataset {{\n  Float32 temp[x = {n}];\n}} simple;\n").encode()
        das = b'Attributes {\n  temp {\n    String units "K";\n  }\n}\n'
        arr = np.arange(n, dtype=">f4").tobytes()
        dods = dds + b"Data:\n" + np.array([n, n], dtype=">u4").tobytes() + arr

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path.endswith(".dds"):
                    body, ctype = dds, "text/plain"
                elif path.endswith(".das"):
                    body, ctype = das, "text/plain"
                elif path.endswith(".dods"):
                    body, ctype = dods, "application/octet-stream"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/simple"


def test_security_limits_presets_replace_pickle_and_alias() -> None:
    assert netcdfrust.SecurityLimits is netcdfx.SecurityLimits
    u64_max = (1 << 64) - 1

    d = SecurityLimits.default()
    u = SecurityLimits.untrusted()
    assert SecurityLimits() == d
    assert d.max_groups == 65_536
    assert d.max_group_depth == 64
    assert d.max_visited_objects == 262_144
    assert d.max_attrs_per_object == 65_536
    assert d.max_string_bytes == 64 * 1024 * 1024
    assert d.max_vlen_elements == 16_777_216
    assert d.max_external_link_depth == 16
    assert d.max_external_file_opens == 65_536
    assert d.max_filter_expansion_ratio == 10_000
    assert d.max_total_alloc_bytes == u64_max
    assert d.max_chunk_bytes == u64_max
    assert d.max_object_header_bytes is None
    assert d.max_metadata_cache_bytes is None

    assert u.max_groups == 1_024
    assert u.max_group_depth == 16
    assert u.max_visited_objects == 4_096
    assert u.max_attrs_per_object == 512
    assert u.max_string_bytes == 1024 * 1024
    assert u.max_vlen_elements == 65_536
    assert u.max_external_link_depth == 2
    assert u.max_external_file_opens == 8
    assert u.max_filter_expansion_ratio == 64
    assert u.max_total_alloc_bytes == 64 * 1024 * 1024
    assert u.max_chunk_bytes == 64 * 1024 * 1024
    assert u.max_object_header_bytes is None
    assert u.max_metadata_cache_bytes is None

    custom = u.replace(
        max_chunk_bytes=8192,
        max_object_header_bytes=16384,
        max_metadata_cache_bytes=32768,
        max_external_file_opens=0,
    )
    assert u.max_chunk_bytes == 64 * 1024 * 1024
    assert custom.max_chunk_bytes == 8192
    assert custom.max_object_header_bytes == 16384
    assert custom.max_metadata_cache_bytes == 32768
    assert custom.max_external_file_opens == 0
    assert custom.max_groups == 1_024

    as_dict = custom.to_dict()
    assert len(as_dict) == 13
    assert SecurityLimits.from_dict(as_dict) == custom
    assert hash(SecurityLimits.from_dict(as_dict)) == hash(custom)
    assert pickle.loads(pickle.dumps(custom)) == custom
    assert "SecurityLimits(" in repr(custom)


def test_security_limits_strict_validation(tmp_path: Path) -> None:
    for field in (
        "max_groups",
        "max_group_depth",
        "max_visited_objects",
        "max_attrs_per_object",
        "max_string_bytes",
        "max_vlen_elements",
        "max_external_link_depth",
        "max_external_file_opens",
        "max_filter_expansion_ratio",
        "max_total_alloc_bytes",
        "max_chunk_bytes",
        "max_object_header_bytes",
        "max_metadata_cache_bytes",
    ):
        with pytest.raises(TypeError):
            SecurityLimits(**{field: True})
        with pytest.raises(TypeError):
            SecurityLimits(**{field: False})
        with pytest.raises(TypeError):
            SecurityLimits(**{field: 1.5})
        with pytest.raises(TypeError):
            SecurityLimits(**{field: "10"})
        with pytest.raises(ValueError):
            SecurityLimits(**{field: -1})
        with pytest.raises(ValueError):
            SecurityLimits(**{field: -(10**40)})
        with pytest.raises(OverflowError):
            SecurityLimits(**{field: 1 << 64})
        with pytest.raises(OverflowError):
            SecurityLimits(**{field: 10**40})

    with pytest.raises(ValueError, match="unknown SecurityLimits field"):
        SecurityLimits.from_dict({"bogus": 1})

    good = _write_simple_file(tmp_path / "good.nc")
    with pytest.raises(ValueError, match="invalid security preset"):
        NcFileHandle.open(str(good), security="paranoid")
    with pytest.raises(TypeError):
        NcFileHandle.open(str(good), security=123)
    with pytest.raises(TypeError):
        NcFileHandle.open(str(good), security=True)


def test_lazy_import_startup_hygiene() -> None:
    code = (
        "import sys, netcdfrust, netcdfx, netcdfrust.cli; "
        "heavy = [m for m in ('numpy', 'xarray', 'dask', 'pandas') if m in sys.modules]; "
        "assert not heavy, f'eagerly imported: {heavy}'; "
        "assert netcdfrust.SecurityLimits is netcdfx.SecurityLimits"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + res.stdout


def test_default_unchanged_on_legitimate_file_and_vds(tmp_path: Path) -> None:
    f0 = _write_simple_file(tmp_path / "s0.nc", time_len=2)
    f1 = _write_simple_file(tmp_path / "s1.nc", time_len=2)
    vds = tmp_path / "agg.nc"
    netcdfrust.aggregate_netcdf([str(f0), str(f1)], str(vds), dim="time", mode="virtual")

    for sec in (None, "default", "untrusted", SecurityLimits.default()):
        with netcdfrust.open(vds, security=sec) as ds:
            assert ds.variables["temp"].shape == (4, 4)
            _ = ds.variables["temp"][:]
        with xr.open_dataset(vds, engine="netcdfrust", security=sec) as xds:
            assert xds["temp"].shape == (4, 4)
        with xr.open_dataset(vds, engine="netcdfx", security=sec) as xds:
            assert xds["temp"].shape == (4, 4)

    with pytest.raises(ResourceLimitError):
        with netcdfrust.open(vds, security=SecurityLimits(max_external_file_opens=0)) as ds:
            _ = ds.variables["temp"][:]


def test_adversarial_fixtures_across_local_mf_xarray_and_ops(tmp_path: Path) -> None:
    deep = _write_deep_nested_file(tmp_path / "deep.nc", depth=20)
    bomb = _write_zip_bomb_file(tmp_path / "bomb.nc", n_elems=16384)
    dense = _write_dense_attrs_file(tmp_path / "dense.nc", n_attrs=16)

    # Default succeeds on deep hierarchy and highly compressible zeros.
    with netcdfrust.open(deep, security="default") as ds:
        assert "g0" in ds.groups
    with netcdfrust.open(bomb, security="default") as ds:
        assert ds.variables["zeros"][:].shape == (16384,)

    # Deep hierarchy exceeds SecurityLimits.untrusted().max_group_depth (16).
    with pytest.raises(ResourceLimitError):
        open_groups_as_dict(deep, security="untrusted")
    with pytest.raises(ResourceLimitError):
        open_datatree(deep, security="untrusted")
    with pytest.raises(ResourceLimitError):
        open_mfdatatree([deep], security="untrusted")
    with pytest.raises(ResourceLimitError):
        dump_cdl(str(deep), security="untrusted")
    with pytest.raises(ResourceLimitError):
        compare_netcdf(str(deep), str(deep), security="untrusted")
    with pytest.raises(ResourceLimitError):
        lint_cf(str(deep), security="untrusted")
    with pytest.raises(ResourceLimitError):
        concat_netcdf([str(deep)], str(tmp_path / "cat.nc"), security="untrusted")
    with pytest.raises(ResourceLimitError):
        subset_netcdf(str(deep), str(tmp_path / "sub.nc"), security="untrusted")
    with pytest.raises(ResourceLimitError):
        convert_netcdf_kind(str(deep), str(tmp_path / "conv.nc"), "netcdf4", security="untrusted")
    with pytest.raises(ResourceLimitError):
        rechunk_netcdf(str(deep), str(tmp_path / "rch.nc"), security="untrusted")
    with pytest.raises(ResourceLimitError):
        transpose_netcdf(str(deep), str(tmp_path / "tr.nc"), {}, security="untrusted")
    with pytest.raises(ResourceLimitError):
        profile_netcdf_read(str(deep), security="untrusted")

    # recover_file enforces security limits as well.
    rec_out = tmp_path / "rec.nc"
    with pytest.raises(ResourceLimitError):
        recover_file(str(deep), str(rec_out), security="untrusted")

    # Zip-bomb chunk exceeds untrusted expansion ratio (64x).
    bomb_bytes = bomb.read_bytes()
    h_bytes = NcFileHandle.from_bytes(bomb_bytes, security="untrusted")
    with pytest.raises(ResourceLimitError):
        h_bytes.read_variable("zeros")

    h_local = NcFileHandle.open(str(bomb), security="untrusted")
    with pytest.raises(ResourceLimitError):
        h_local.read_variable("zeros")

    with netcdfrust.open(bomb, security="untrusted") as ds:
        with pytest.raises(ResourceLimitError):
            _ = ds.variables["zeros"][:]

    with compat.Dataset(bomb, "r", security="untrusted") as cds:
        with pytest.raises(ResourceLimitError):
            _ = cds.variables["zeros"][:]

    with open_dataset(bomb, security="untrusted") as xds:
        with pytest.raises(ResourceLimitError):
            _ = xds["zeros"].values

    with xr.open_dataset(bomb, engine="netcdfx", security="untrusted") as xds:
        with pytest.raises(ResourceLimitError):
            _ = xds["zeros"].values

    # Store/BackendArray pickle round-trip preserves security limits.
    store = NetcdfRustDataStore(bomb, security=SecurityLimits.untrusted())
    rt_store = pickle.loads(pickle.dumps(store))
    assert rt_store._security == SecurityLimits.untrusted()
    clear_file_cache()
    with pytest.raises(ResourceLimitError):
        rt_store._reopen_handle().read_variable("zeros")
    store.close()

    # Multi-file paths enforce security.
    mf_store = MfNcStore.open([str(bomb)], security="untrusted")
    with pytest.raises(ResourceLimitError):
        mf_store.read_file_slice(0, "zeros", [("s", 0, 16384, 1)])

    with compat.MFDataset([str(bomb)], security="untrusted") as mfd:
        with pytest.raises(ResourceLimitError):
            _ = mfd.variables["zeros"][:]

    with open_mfdataset([str(bomb)], concat_dim="n", combine="nested", security="untrusted") as mfx:
        with pytest.raises(ResourceLimitError):
            _ = mfx["zeros"].values

    # Custom tight limits.
    tight_attr = SecurityLimits(max_attrs_per_object=4)
    with pytest.raises(ResourceLimitError):
        NcFileHandle.open(str(dense), security=tight_attr).group_metadata()

    tight_chunk = SecurityLimits(max_chunk_bytes=128)
    with pytest.raises(ResourceLimitError):
        NcFileHandle.open(str(bomb), security=tight_chunk).read_variable("zeros")

    tight_hdr = SecurityLimits(max_object_header_bytes=16)
    with pytest.raises(ResourceLimitError):
        NcFileHandle.open(str(deep), security=tight_hdr).group_metadata()

    tight_alloc = SecurityLimits(max_total_alloc_bytes=32)
    with pytest.raises(ResourceLimitError):
        NcFileHandle.open(str(bomb), security=tight_alloc).read_variable("zeros")

    # scan_file reports zip-bomb decompression rejection with non-zero exit code.
    scan_rep = scan_file(str(bomb), security="untrusted")
    assert int(scan_rep["exit_code"]) != 0
    val_rep = validate_netcdf(str(bomb), security="untrusted")
    assert val_rep["exit_code"] != 0
    with pytest.raises(ResourceLimitError):
        repack_netcdf(str(deep), str(tmp_path / "repack.nc"), security="untrusted")


def test_remote_nczarr_and_dap_security_forwarding(tmp_path: Path) -> None:
    bomb = _write_zip_bomb_file(tmp_path / "remote_bomb.nc", n_elems=16384)
    payload = bomb.read_bytes()

    # Range reader path.
    h_rr = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        security="untrusted",
    )
    with pytest.raises(ResourceLimitError):
        h_rr.read_variable("zeros")

    # HTTP range streaming path (open_http and open_remote).
    with _RangeHttpServer(payload) as srv:
        h_http = NcFileHandle.open_http(srv.url, security="untrusted")
        with pytest.raises(ResourceLimitError):
            h_http.read_variable("zeros")
        h_rem = open_remote(srv.url, security=SecurityLimits(max_chunk_bytes=64))
        with pytest.raises(ResourceLimitError):
            h_rem.read_variable("zeros")

    # NCZarr directory & zip paths forward max_chunk_bytes / max_metadata_cache_bytes.
    zdir = tmp_path / "store.zarr"
    writer = NczarrWriterHandle.create(str(zdir), format="nczarr_v2", consolidate=True)
    writer.define_dimension("", "x", 8, is_unlimited=False)
    writer.define_variable("", "temp", "<f4", ["x"], chunk_shape=[8])
    writer.write_variable("temp", np.arange(8, dtype="<f4").tobytes())
    writer.finish()

    z_ok = NczarrDatasetHandle.open_directory(str(zdir), security="default")
    assert z_ok.read_variable("temp").shape == (8,)

    z_lim = NczarrDatasetHandle.open_directory(
        str(zdir),
        security=SecurityLimits(max_chunk_bytes=8),
    )
    with pytest.raises(ResourceLimitError, match="max_chunk_bytes"):
        z_lim.read_variable("temp")

    with pytest.raises(ResourceLimitError, match="max_metadata_bytes"):
        NczarrDatasetHandle.open_directory(
            str(zdir),
            security=SecurityLimits(max_total_alloc_bytes=8),
        )

    zdir_big = tmp_path / "store_big.zarr"
    wb = NczarrWriterHandle.create(str(zdir_big), format="nczarr_v2", consolidate=False)
    wb.define_dimension("", "x", 512, is_unlimited=False)
    wb.define_variable("", "big", "<f4", ["x"], chunk_shape=[512])
    wb.write_variable("big", np.arange(512, dtype="<f4").tobytes())
    wb.finish()
    z_alloc_chunk = NczarrDatasetHandle.open_directory(
        str(zdir_big),
        security=SecurityLimits(max_total_alloc_bytes=1024),
    )
    with pytest.raises(ResourceLimitError, match="max_chunk_bytes"):
        z_alloc_chunk.read_variable("big")

    with pytest.raises(ResourceLimitError, match="max_metadata_bytes"):
        open_nczarr(str(zdir), security=SecurityLimits(max_metadata_cache_bytes=8))

    z_zip = tmp_path / "store.zarr.zip"
    zw = NczarrWriterHandle.create(str(z_zip), format="nczarr_v2", consolidate=True)
    zw.define_dimension("", "x", 8, is_unlimited=False)
    zw.define_variable("", "temp", "<f4", ["x"], chunk_shape=[8])
    zw.write_variable("temp", np.arange(8, dtype="<f4").tobytes())
    zw.finish()
    with pytest.raises(ResourceLimitError, match="max_zip_entry_bytes"):
        NczarrDatasetHandle.open_zip(
            str(z_zip),
            security=SecurityLimits(max_total_alloc_bytes=8),
        )

    # DAP path forwards max_read_bytes / max_response_bytes and raises ResourceLimitError.
    with _SimpleDap2Server(n=8) as dap_srv:
        d_ok = open_dap(dap_srv.url, version="dap2", security="default")
        assert d_ok.read_variable("temp").shape == (8,)
        with pytest.raises(ResourceLimitError):
            d_lim = DapDatasetHandle.open(
                dap_srv.url,
                version="dap2",
                security=SecurityLimits(max_total_alloc_bytes=8),
            )
            d_lim.read_variable("temp")


def test_cli_security_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _write_simple_file(tmp_path / "good.nc")
    deep = _write_deep_nested_file(tmp_path / "deep.nc", depth=20)
    bomb = _write_zip_bomb_file(tmp_path / "bomb.nc", n_elems=16384)

    # Legitimate file passes under --untrusted and explicit --max-* flags.
    assert (
        cli.main(
            [
                "info",
                str(good),
                "--untrusted",
                "--max-chunk-bytes",
                "1048576",
                "--max-object-header-bytes",
                "1048576",
                "--max-metadata-cache-bytes",
                "1048576",
                "--max-total-alloc-bytes",
                "16777216",
                "--max-external-file-opens",
                "4",
                "--max-filter-expansion-ratio",
                "64",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Adversarial fixtures fail cleanly across read/inspect/copy/subset/convert/rechunk/scan/dump/diff/cf-check/cat/trace/repack.
    for argv in (
        ["info", str(deep), "--untrusted"],
        ["stats", str(bomb), "--untrusted"],
        ["dump", str(deep), "--untrusted"],
        ["diff", str(deep), str(deep), "--untrusted"],
        ["cf-check", str(deep), "--untrusted"],
        ["validate", str(bomb), "--untrusted"],
        ["scan", str(bomb), "--untrusted"],
        ["copy", str(deep), "-o", str(tmp_path / "c.nc"), "--untrusted"],
        ["subset", str(deep), "-o", str(tmp_path / "s.nc"), "--untrusted"],
        ["convert", str(deep), "-o", str(tmp_path / "k.nc"), "-k", "nc4", "--untrusted"],
        ["rechunk", str(deep), "-o", str(tmp_path / "r.nc"), "--untrusted"],
        ["cat", str(deep), "-o", str(tmp_path / "cat.nc"), "--untrusted"],
        ["trace", str(deep), "--untrusted"],
        ["repack", str(deep), "-o", str(tmp_path / "rp.nc"), "--untrusted"],
        ["info", str(bomb), "--values", "--max-filter-expansion-ratio", "10"],
        ["stats", str(bomb), "--max-chunk-bytes", "64"],
    ):
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc != 0, f"expected non-zero exit for {argv}, got stdout={captured.out!r}"


def test_vds_security_limits_caching_and_slice_skip(tmp_path: Path) -> None:
    f0 = _write_simple_file(tmp_path / "vds_s0.nc", time_len=2)
    f1 = _write_simple_file(tmp_path / "vds_s1.nc", time_len=2)
    vds = tmp_path / "vds_agg.nc"
    netcdfrust.aggregate_netcdf([str(f0), str(f1)], str(vds), dim="time", mode="virtual")

    # Slicing only f0's time range must skip f1 and succeed with max_external_file_opens=1.
    with netcdfrust.open(vds, security=SecurityLimits(max_external_file_opens=1)) as ds:
        sub = ds.variables["temp"][0:2, :]
        assert sub.shape == (2, 4)

    # Tight max_total_alloc_bytes must reject VDS slice read with ResourceLimitError.
    with pytest.raises(ResourceLimitError):
        with netcdfrust.open(vds, security=SecurityLimits(max_total_alloc_bytes=8)) as ds:
            _ = ds.variables["temp"][0:2, :]


def test_phony_dims_propagates_resource_limit(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "phony_vlen.h5"
    with h5py.File(p, "w") as hf:
        ds = hf.create_dataset("data", data=np.arange(4, dtype=np.int32))
        ds.attrs["long_vlen"] = np.array(["x" * 256, "y" * 256], dtype=object)

    for mode in ("sort", "access"):
        with pytest.raises(ResourceLimitError):
            with netcdfrust.open(
                p,
                phony_dims=mode,
                security=SecurityLimits(max_total_alloc_bytes=16),
            ) as _:
                pass


def test_external_links_blocked_by_default_and_untrusted_opt_in_allowed(tmp_path: Path) -> None:
    from netcdfrust import compat_h5py

    ext_path = tmp_path / "target.h5"
    secret = np.array([42.0, 84.0], dtype=np.float64)
    with compat_h5py.File(ext_path, "w") as ef:
        ef.create_dataset("secret", data=secret)

    main_path = tmp_path / "main.h5"
    with compat_h5py.File(main_path, "w") as mf:
        mf.create_dataset("local", data=np.array([1.0, 2.0], dtype=np.float64))
        mf["ext_link"] = compat_h5py.ExternalLink("target.h5", "/secret")

    # Default (allow_external_links=False) and security="untrusted" must block external link resolution.
    for kwargs in (
        {},
        {"allow_external_links": False},
        {"security": "untrusted"},
        {"allow_external_links": False, "security": "untrusted"},
    ):
        handle = NcFileHandle.open(str(main_path), **kwargs)
        try:
            var_names = {v[0] for v in handle.group_metadata()[1]}
            assert "local" in var_names
            assert "ext_link" not in var_names
            with pytest.raises(KeyError):
                handle.read_variable("ext_link")
        finally:
            del handle

        with compat_h5py.File(main_path, "r", **kwargs) as hf:
            assert isinstance(hf.get("ext_link", getlink=True), compat_h5py.ExternalLink)
            with pytest.raises(KeyError):
                _ = hf["ext_link"]

        with netcdfrust.open(main_path, **kwargs) as ds:
            assert "local" in ds.variables
            assert "ext_link" not in ds.variables

        with xr.open_dataset(main_path, engine="netcdfrust", **kwargs) as xds:
            assert "local" in xds.variables
            assert "ext_link" not in xds.variables

    raw = main_path.read_bytes()
    for kwargs in (
        {},
        {"allow_external_links": False},
        {"security": "untrusted"},
    ):
        mem_handle = NcFileHandle.from_bytes(raw, **kwargs)
        try:
            assert "ext_link" not in {v[0] for v in mem_handle.group_metadata()[1]}
            with pytest.raises(KeyError):
                mem_handle.read_variable("ext_link")
        finally:
            del mem_handle

    # Explicit opt-in allows external link resolution within the confined base directory.
    opt_in = NcFileHandle.open(str(main_path), allow_external_links=True)
    try:
        assert "ext_link" in {v[0] for v in opt_in.group_metadata()[1]}
        np.testing.assert_array_equal(np.asarray(opt_in.read_variable("ext_link")), secret)
    finally:
        del opt_in

    mem_opt_in = NcFileHandle.from_bytes(raw, allow_external_links=True, external_base_dir=str(tmp_path))
    try:
        assert "ext_link" in {v[0] for v in mem_opt_in.group_metadata()[1]}
        np.testing.assert_array_equal(np.asarray(mem_opt_in.read_variable("ext_link")), secret)
    finally:
        del mem_opt_in

    with compat_h5py.File(main_path, "r", allow_external_links=True) as hf:
        np.testing.assert_array_equal(hf["ext_link"][:], secret)

    with netcdfrust.open(main_path, allow_external_links=True) as ds:
        np.testing.assert_array_equal(np.asarray(ds.variables["ext_link"][:]), secret)

    with xr.open_dataset(main_path, engine="netcdfrust", allow_external_links=True) as xds:
        np.testing.assert_array_equal(xds["ext_link"].values, secret)
