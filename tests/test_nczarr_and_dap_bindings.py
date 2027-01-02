"""Integration tests for pure-Rust NCZarr v2, Zarr v2/v3, and DAP2/DAP4 bindings."""

from __future__ import annotations

import http.server
import json
import pathlib
import re
import struct
import subprocess
import sys
import threading
import urllib.parse
import zlib
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
import netcdfx
from netcdfrust import DapDatasetHandle, NczarrDatasetHandle, NczarrWriterHandle
from netcdfrust.cli import main as cli_main


def _crc32_dap4(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _build_dods_f32(var_name: str, dims: list[tuple[str | None, int]], arr: np.ndarray) -> bytes:
    dim_str = "".join(f"[{name} = {size}]" if name else f"[{size}]" for name, size in dims)
    dds = f"Dataset {{\n  Float32 {var_name}{dim_str};\n}} test.nc;\n"
    flat = np.ascontiguousarray(arr, dtype=">f4").ravel()
    count = int(flat.size)
    header = dds.encode("utf-8") + b"\nData:\n" + struct.pack(">II", count, count)
    return header + flat.tobytes()


def _build_dap4_response_f32_le(
    path_var: str,
    dims: list[tuple[str | None, int]],
    arr: np.ndarray,
    *,
    attrs: dict[str, Any] | None = None,
) -> bytes:
    group_name, var_name = path_var.rsplit("/", 1) if "/" in path_var else ("", path_var)
    dims_xml = "".join(
        f'<Dim size="{size}"/>' if name is None else f'<Dim name="{name}"/>' for name, size in dims
    )
    shared_dims = "".join(
        f'<Dimension name="{name}" size="{size}"/>' for name, size in dims if name is not None
    )
    attr_xml = "".join(
        f'<Attribute name="{k}" type="String"><Value>{v}</Value></Attribute>'
        for k, v in (attrs or {}).items()
    )
    var_xml = f'<Float32 name="{var_name}">{dims_xml}{attr_xml}</Float32>'
    body = (
        f'<Group name="{group_name}">{shared_dims}{var_xml}</Group>'
        if group_name
        else f"{shared_dims}{var_xml}"
    )
    dmr = f'<Dataset name="sub" dapVersion="4.0" dmrVersion="1.0">{body}</Dataset>\r\n\r\n'.encode()
    payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    payload_with_crc = payload + struct.pack("<I", _crc32_dap4(payload))
    chunk_end = 0x01
    chunk_le = 0x04
    hdr1 = bytes([chunk_le, (len(dmr) >> 16) & 0xFF, (len(dmr) >> 8) & 0xFF, len(dmr) & 0xFF])
    hdr2 = bytes(
        [
            chunk_end,
            (len(payload_with_crc) >> 16) & 0xFF,
            (len(payload_with_crc) >> 8) & 0xFF,
            len(payload_with_crc) & 0xFF,
        ]
    )
    return hdr1 + dmr + hdr2 + payload_with_crc


def _build_dap4_response_strings_le(
    var_name: str,
    values: list[str],
) -> bytes:
    dmr = (
        f'<Dataset name="sub" dapVersion="4.0" dmrVersion="1.0">'
        f'<String name="{var_name}"><Dim size="{len(values)}"/></String>'
        f"</Dataset>\r\n\r\n"
    ).encode()
    parts = [struct.pack("<Q", len(v.encode("utf-8"))) + v.encode("utf-8") for v in values]
    payload = b"".join(parts)
    payload_with_crc = payload + struct.pack("<I", _crc32_dap4(payload))
    hdr1 = bytes([0x04, (len(dmr) >> 16) & 0xFF, (len(dmr) >> 8) & 0xFF, len(dmr) & 0xFF])
    hdr2 = bytes(
        [
            0x01,
            (len(payload_with_crc) >> 16) & 0xFF,
            (len(payload_with_crc) >> 8) & 0xFF,
            len(payload_with_crc) & 0xFF,
        ]
    )
    return hdr1 + dmr + hdr2 + payload_with_crc


def _parse_dap_slice_spec(spec: str, shape: tuple[int, ...]) -> tuple[tuple[slice | int, ...], list[int]]:
    parts = re.findall(r"\[([^\]]+)\]", spec)
    assert len(parts) == len(shape), f"slice rank mismatch: {spec!r} for shape {shape}"
    key: list[slice | int] = []
    wire_shape: list[int] = []
    for raw, dim_len in zip(parts, shape, strict=True):
        if ":" in raw:
            toks = [int(t) for t in raw.split(":")]
            if len(toks) == 2:
                start, stop = toks
                stride = 1
            else:
                start, stride, stop = toks
            assert 0 <= start <= stop < dim_len
            idxs = range(start, stop + 1, stride)
            key.append(slice(start, stop + 1, stride))
            wire_shape.append(len(idxs))
        else:
            idx = int(raw)
            assert 0 <= idx < dim_len
            key.append(idx)
            wire_shape.append(1)
    return tuple(key), wire_shape


class _MockDapAndZarrServer:
    def __init__(
        self,
        temp_grid: np.ndarray,
        zarr_root: pathlib.Path | None = None,
        *,
        zarr_fault: str | None = None,
    ) -> None:
        self.temp_grid = np.ascontiguousarray(temp_grid, dtype="<f4")
        self.zarr_root = zarr_root
        self.zarr_fault = zarr_fault
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _record(self, method: str, target: str, byte_count: int, range_hdr: str | None = None) -> None:
        with self._lock:
            self.requests.append(
                {
                    "method": method,
                    "target": target,
                    "bytes": byte_count,
                    "range": range_hdr,
                }
            )

    def clear_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def __enter__(self) -> _MockDapAndZarrServer:
        parent = self
        rows, cols = self.temp_grid.shape
        x_coord = np.arange(cols, dtype="<f4") * 10.0
        y_coord = np.arange(rows, dtype="<f4") * 5.0

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(
                self,
                status: int,
                body: bytes,
                ctype: str = "application/octet-stream",
                extra: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if extra:
                    for k, v in extra.items():
                        self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_HEAD(self) -> None:
                self._serve(head_only=True)

            def do_GET(self) -> None:
                self._serve(head_only=False)

            def _serve(self, *, head_only: bool) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                query = urllib.parse.unquote(parsed.query)
                range_hdr = self.headers.get("Range")

                if path.startswith("/zarr/") and parent.zarr_root is not None:
                    rel = path[len("/zarr/") :]
                    fpath = parent.zarr_root / rel
                    if not fpath.is_file():
                        parent._record(self.command, self.path, 0, range_hdr)
                        self._send(404, b"not found", "text/plain")
                        return
                    raw = fpath.read_bytes()
                    if head_only:
                        parent._record("HEAD", self.path, 0, range_hdr)
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        return
                    if range_hdr and range_hdr.startswith("bytes="):
                        if parent.zarr_fault == "wrong_range":
                            body = b"0123"
                            parent._record("GET", self.path, len(body), range_hdr)
                            self._send(
                                206,
                                body,
                                extra={"Content-Range": "bytes 0-3/10"},
                            )
                            return
                        spec = range_hdr[6:].strip()
                        if spec.startswith("-"):
                            suffix = int(spec[1:])
                            start = max(0, len(raw) - suffix)
                            end_incl = len(raw) - 1
                        else:
                            s_str, e_str = spec.split("-", 1)
                            start = int(s_str)
                            end_incl = int(e_str) if e_str else len(raw) - 1
                        chunk = raw[start : end_incl + 1]
                        parent._record("GET", self.path, len(chunk), range_hdr)
                        extra = (
                            None
                            if parent.zarr_fault == "missing_cr"
                            else {"Content-Range": f"bytes {start}-{end_incl}/{len(raw)}"}
                        )
                        self._send(206, chunk, extra=extra)
                        return
                    parent._record("GET", self.path, len(raw), range_hdr)
                    self._send(200, raw)
                    return

                if path.endswith(".dds"):
                    dds = (
                        "Dataset {\n"
                        f"  Float32 y[y = {rows}];\n"
                        f"  Float32 x[x = {cols}];\n"
                        f"  Float32 temp[y = {rows}][x = {cols}];\n"
                        "} grid.nc;\n"
                    ).encode()
                    parent._record(self.command, self.path, len(dds), range_hdr)
                    self._send(200, dds, "text/plain")
                    return

                if path.endswith(".das"):
                    das = (
                        b"Attributes {\n"
                        b'  NC_GLOBAL { String title "mock-dap2"; }\n'
                        b'  temp { String units "degC"; Float32 _FillValue -9999.0; }\n'
                        b'  y { String units "m"; }\n'
                        b'  x { String units "m"; }\n'
                        b"}\n"
                    )
                    parent._record(self.command, self.path, len(das), range_hdr)
                    self._send(200, das, "text/plain")
                    return

                if path.endswith(".dods"):
                    if query.startswith("temp["):
                        key, wshape = _parse_dap_slice_spec(query[len("temp") :], (rows, cols))
                        sub = np.asarray(parent.temp_grid[key], dtype=">f4").reshape(wshape)
                        dims = [("y", wshape[0]), ("x", wshape[1])]
                        body = _build_dods_f32("temp", dims, sub)
                    elif query == "temp":
                        body = _build_dods_f32("temp", [("y", rows), ("x", cols)], parent.temp_grid)
                    elif query.startswith("y["):
                        key, wshape = _parse_dap_slice_spec(query[len("y") :], (rows,))
                        sub = np.asarray(y_coord[key], dtype=">f4").reshape(wshape)
                        body = _build_dods_f32("y", [("y", wshape[0])], sub)
                    elif query == "y":
                        body = _build_dods_f32("y", [("y", rows)], y_coord)
                    elif query.startswith("x["):
                        key, wshape = _parse_dap_slice_spec(query[len("x") :], (cols,))
                        sub = np.asarray(x_coord[key], dtype=">f4").reshape(wshape)
                        body = _build_dods_f32("x", [("x", wshape[0])], sub)
                    elif query == "x":
                        body = _build_dods_f32("x", [("x", cols)], x_coord)
                    else:
                        parent._record(self.command, self.path, 0, range_hdr)
                        self._send(400, f"unsupported query: {query}".encode(), "text/plain")
                        return
                    parent._record(self.command, self.path, len(body), range_hdr)
                    self._send(200, body)
                    return

                if path.endswith(".dmr"):
                    dmr = (
                        '<Dataset name="mock_dap4" dapVersion="4.0" dmrVersion="1.0">'
                        f'<Dimension name="y" size="{rows}"/>'
                        f'<Dimension name="x" size="{cols}"/>'
                        '<Attribute name="title" type="String"><Value>mock-dap4</Value></Attribute>'
                        '<Float32 name="y"><Dim name="/y"/></Float32>'
                        '<Float32 name="x"><Dim name="/x"/></Float32>'
                        '<Float32 name="temp"><Dim name="/y"/><Dim name="/x"/>'
                        '<Attribute name="units" type="String"><Value>K</Value></Attribute>'
                        "</Float32>"
                        '<String name="label"><Dim name="/y"/></String>'
                        '<Group name="diag">'
                        '<Float32 name="scaled"><Dim name="/y"/><Dim name="/x"/></Float32>'
                        "</Group>"
                        "</Dataset>"
                    ).encode()
                    parent._record(self.command, self.path, len(dmr), range_hdr)
                    self._send(200, dmr, "application/vnd.opendap.org.dmr+xml")
                    return

                if path.endswith(".dap"):
                    ce = ""
                    if "dap4.ce=" in query:
                        ce = query.split("dap4.ce=", 1)[1].split("&", 1)[0]
                    target_var = ce.split("[", 1)[0].lstrip("/")
                    spec = ce[len(ce.split("[", 1)[0]) :] if "[" in ce else ""
                    if target_var == "temp":
                        if spec:
                            key, wshape = _parse_dap_slice_spec(spec, (rows, cols))
                            sub = np.asarray(parent.temp_grid[key], dtype="<f4").reshape(wshape)
                        else:
                            sub = parent.temp_grid
                            wshape = [rows, cols]
                        body = _build_dap4_response_f32_le(
                            "temp",
                            [(None, wshape[0]), (None, wshape[1])],
                            sub,
                            attrs={"units": "K"},
                        )
                    elif target_var == "diag/scaled":
                        full_scaled = parent.temp_grid * 2.0
                        if spec:
                            key, wshape = _parse_dap_slice_spec(spec, (rows, cols))
                            sub = np.asarray(full_scaled[key], dtype="<f4").reshape(wshape)
                        else:
                            sub = full_scaled
                            wshape = [rows, cols]
                        body = _build_dap4_response_f32_le(
                            "diag/scaled",
                            [(None, wshape[0]), (None, wshape[1])],
                            sub,
                        )
                    elif target_var == "y":
                        sub = (
                            y_coord
                            if not spec
                            else np.asarray(y_coord[_parse_dap_slice_spec(spec, (rows,))[0]], dtype="<f4")
                        )
                        body = _build_dap4_response_f32_le("y", [(None, int(sub.size))], sub)
                    elif target_var == "x":
                        sub = (
                            x_coord
                            if not spec
                            else np.asarray(x_coord[_parse_dap_slice_spec(spec, (cols,))[0]], dtype="<f4")
                        )
                        body = _build_dap4_response_f32_le("x", [(None, int(sub.size))], sub)
                    elif target_var == "label":
                        labels = [f"row-{i}" for i in range(rows)]
                        if spec:
                            key, _ = _parse_dap_slice_spec(spec, (rows,))
                            selected_lbl = labels[key[0]]
                            labels = [selected_lbl] if isinstance(selected_lbl, str) else list(selected_lbl)
                        body = _build_dap4_response_strings_le("label", labels)
                    else:
                        parent._record(self.command, self.path, 0, range_hdr)
                        self._send(400, f"unsupported dap4.ce={ce}".encode(), "text/plain")
                        return
                    parent._record(self.command, self.path, len(body), range_hdr)
                    self._send(200, body, "application/vnd.opendap.org.dap4.data")
                    return

                parent._record(self.command, self.path, 0, range_hdr)
                self._send(404, b"not found", "text/plain")

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def url(self, path: str, scheme: str = "http") -> str:
        assert self._httpd is not None
        port = self._httpd.server_address[1]
        clean = path if path.startswith("/") else f"/{path}"
        return f"{scheme}://127.0.0.1:{port}{clean}"

    def __exit__(self, *args: object) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _create_sample_store(
    path: pathlib.Path,
    fmt: str,
    *,
    consolidate: bool = True,
    sharded: bool = False,
) -> dict[str, np.ndarray]:
    y = np.arange(8, dtype="<f4") * 2.0
    x = np.arange(12, dtype="<f4") * 3.0
    temp = np.arange(8 * 12, dtype="<f4").reshape(8, 12)
    mask = (temp % 7 == 0).astype(np.bool_)
    scalar = np.float64(42.5)
    nested = np.arange(8 * 12, dtype="<i4").reshape(8, 12) + 100
    fill_f32 = struct.pack("<f", -999.0)

    w = NczarrWriterHandle.create(str(path), format=fmt, consolidate=consolidate)
    w.define_dimension("", "y", 8)
    w.define_dimension("", "x", 12)
    w.set_group_attribute("", "title", f"sample-{fmt}")
    w.create_group("sub")

    if sharded:
        w.define_variable(
            "",
            "y",
            "<f4",
            ["y"],
            chunk_shape=[4],
            shard_shape=[8],
            codecs=[{"name": "bytes", "endian": "little"}, {"name": "crc32c"}],
            attrs={"units": "m"},
        )
        w.define_variable(
            "",
            "x",
            "<f4",
            ["x"],
            chunk_shape=[4],
            shard_shape=[12],
            codecs=[{"name": "bytes", "endian": "little"}, {"name": "crc32c"}],
            attrs={"units": "m"},
        )
        w.define_variable(
            "",
            "temp",
            "<f4",
            ["y", "x"],
            chunk_shape=[4, 4],
            shard_shape=[8, 12],
            fill_value=fill_f32,
            codecs=[{"name": "bytes", "endian": "little"}, {"name": "crc32c"}],
            attrs={"units": "degC", "_FillValue": -999.0},
        )
    else:
        comp = [{"name": "gzip", "level": 4}] if fmt == "zarr_v3" else [{"name": "zlib", "level": 4}]
        w.define_variable("", "y", "<f4", ["y"], chunk_shape=[4], codecs=comp, attrs={"units": "m"})
        w.define_variable("", "x", "<f4", ["x"], chunk_shape=[4], codecs=comp, attrs={"units": "m"})
        w.define_variable(
            "",
            "temp",
            "<f4",
            ["y", "x"],
            chunk_shape=[4, 4],
            fill_value=fill_f32,
            codecs=comp,
            attrs={"units": "degC", "_FillValue": -999.0},
        )
    w.define_variable("", "mask", "|b1", ["y", "x"], chunk_shape=[4, 6], attrs={"flag": "valid"})
    if fmt == "nczarr_v2":
        w.define_variable("", "scalar_val", "<f8", [], is_scalar=True, attrs={"note": "0d"})
    w.define_variable("sub", "nested", "<i4", ["y", "x"], chunk_shape=[4, 4], attrs={"scale": 1})

    w.write_variable("y", y.tobytes())
    w.write_variable("x", x.tobytes())
    w.write_variable("temp", temp.tobytes())
    w.write_variable("mask", mask.tobytes())
    if fmt == "nczarr_v2":
        w.write_variable("scalar_val", scalar.tobytes())
    w.write_variable("sub/nested", nested.tobytes())
    w.finish()
    return {"y": y, "x": x, "temp": temp, "mask": mask, "nested": nested, "scalar_val": scalar}


def test_lazy_import_startup_hygiene() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfx, netcdfrust.cli\n"
        "blocked = ('numpy', 'xarray', 'dask', 'pandas', 'urllib.request', 'asyncio', 'fsspec', 'obstore', 'zipfile', 'netcdfrust.remote')\n"
        "loaded = [m for m in blocked if m in sys.modules]\n"
        "assert not loaded, f'eagerly imported: {loaded}'\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("fmt", ["nczarr_v2", "zarr_v2", "zarr_v3"])
def test_local_directory_and_zip_stores_python_xarray_and_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    fmt: str,
) -> None:
    is_v3 = fmt == "zarr_v3"
    dir_store = tmp_path / f"sample_{fmt}.zarr"
    zip_store = tmp_path / f"sample_{fmt}.zarr.zip"
    expected = _create_sample_store(dir_store, fmt, consolidate=True, sharded=is_v3)
    _create_sample_store(zip_store, fmt, consolidate=True, sharded=is_v3)

    if is_v3:
        # Inject Zarr v3 consolidated_metadata into root zarr.json to verify fast single-doc open.
        root_json = json.loads((dir_store / "zarr.json").read_text(encoding="utf-8"))
        cons: dict[str, Any] = {}
        for rel in ("y", "x", "temp", "mask", "sub", "sub/nested"):
            cons[rel] = json.loads((dir_store / rel / "zarr.json").read_text(encoding="utf-8"))
        root_json["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": cons}
        (dir_store / "zarr.json").write_text(json.dumps(root_json), encoding="utf-8")

    expected_fmt = {"nczarr_v2": "NCZARR_V2", "zarr_v2": "ZARR_V2", "zarr_v3": "ZARR_V3"}[fmt]

    for target, mode_uri in (
        (dir_store, f"file://{dir_store}#mode=nczarr,file"),
        (zip_store, f"file://{zip_store}#mode=nczarr,zip"),
    ):
        with netcdfrust.open(target) as ds:
            assert ds.file_format == expected_fmt
            assert ds.attrs["title"] == f"sample-{fmt}"
            assert ds.variables["temp"].dtype == np.float32
            assert ds.variables["temp"].attrs["units"] == "degC"
            assert ds.variables["temp"].attrs["_FillValue"] == pytest.approx(-999.0)
            np.testing.assert_array_equal(ds.variables["temp"][:], expected["temp"])
            np.testing.assert_array_equal(
                ds.variables["temp"][1:7:2, 2:10:3], expected["temp"][1:7:2, 2:10:3]
            )
            np.testing.assert_array_equal(ds.variables["temp"][::-1, ::-2], expected["temp"][::-1, ::-2])
            np.testing.assert_array_equal(ds.variables["mask"][:], expected["mask"])
            assert ds.variables["mask"].dtype == np.bool_
            np.testing.assert_array_equal(ds["sub/nested"][2:6, 3:9], expected["nested"][2:6, 3:9])
            if fmt == "nczarr_v2":
                assert ds.variables["scalar_val"].shape == ()
                assert ds.variables["scalar_val"][()].item() == pytest.approx(42.5)

        # Transparent netcdfx alias and #mode=nczarr URI dispatch
        with netcdfx.open(mode_uri) as ds_alias:
            assert ds_alias.file_format == expected_fmt
            np.testing.assert_array_equal(ds_alias.variables["temp"][2:5, 1:4], expected["temp"][2:5, 1:4])

        # xarray engines ("netcdfrust" and "netcdfx")
        for engine in ("netcdfrust", "netcdfx"):
            with xr.open_dataset(target, engine=engine, mask_and_scale=True) as xds:
                assert xds.attrs["title"] == f"sample-{fmt}"
                assert xds["temp"].dtype == np.float32
                assert xds["temp"].encoding.get("_FillValue") == pytest.approx(-999.0)
                np.testing.assert_array_equal(xds["temp"].values, expected["temp"])
                np.testing.assert_array_equal(
                    xds["temp"].isel(y=slice(1, 7, 2), x=slice(2, 11, 3)).values,
                    expected["temp"][1:7:2, 2:11:3],
                )
                np.testing.assert_array_equal(xds["mask"].values, expected["mask"])

        # CLI info + dump (-k, -h, --json, -x)
        assert cli_main(["info", str(target), "--json"]) == 0
        info_payload = json.loads(capsys.readouterr().out)
        assert info_payload["format"] == expected_fmt
        assert info_payload["dimensions"]["y"] == 8
        assert "temp" in info_payload["variables"]

        assert cli_main(["dump", str(target), "-k"]) == 0
        assert capsys.readouterr().out.strip() == expected_fmt

        assert cli_main(["dump", str(target), "-x", "-h"]) == 0
        assert "ncml-2.2" in capsys.readouterr().out

    # Direct NczarrDatasetHandle sharded chunk read check
    if is_v3:
        handle = NczarrDatasetHandle.open_directory(str(dir_store))
        meta = handle.array_metadata("temp")
        assert meta["sharding"] is not None
        assert meta["sharding"]["chunk_shape"] == [4, 4]
        inner = handle.read_chunk("temp", [1, 2])
        np.testing.assert_array_equal(inner, expected["temp"][4:8, 8:12])

    # CLI copy & subset from Zarr/NCZarr to local NetCDF-4 and back to Zarr v2
    nc_out = tmp_path / f"copied_{fmt}.nc"
    assert cli_main(["copy", str(dir_store), "-o", str(nc_out), "-k", "netcdf4"]) == 0
    _ = capsys.readouterr()
    with xr.open_dataset(nc_out, engine="netcdfrust") as xds:
        np.testing.assert_array_equal(xds["temp"].values, expected["temp"])

    sub_out = tmp_path / f"sub_{fmt}.zarr"
    assert (
        cli_main(
            [
                "subset",
                str(dir_store),
                "-o",
                str(sub_out),
                "-v",
                "temp",
                "-d",
                "y,1,6,2",
                "-d",
                "x,2,10,3",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    with xr.open_dataset(sub_out, engine="netcdfrust") as xds:
        np.testing.assert_array_equal(xds["temp"].values, expected["temp"][1:6:2, 2:10:3])


def test_http_zarr_v3_sharding_uses_range_requests(tmp_path: pathlib.Path) -> None:
    grid = np.arange(8 * 12, dtype="<f4").reshape(8, 12)
    zarr_dir = tmp_path / "remote_sharded.zarr"
    _create_sample_store(zarr_dir, "zarr_v3", consolidate=True, sharded=True)
    root_json = json.loads((zarr_dir / "zarr.json").read_text(encoding="utf-8"))
    cons = {
        rel: json.loads((zarr_dir / rel / "zarr.json").read_text(encoding="utf-8"))
        for rel in ("y", "x", "temp", "mask", "sub", "sub/nested")
    }
    root_json["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": cons}
    (zarr_dir / "zarr.json").write_text(json.dumps(root_json), encoding="utf-8")

    with _MockDapAndZarrServer(grid, zarr_root=zarr_dir) as srv:
        url = srv.url("/zarr") + "#mode=nczarr,bytes"
        with netcdfrust.open(url) as ds:
            assert ds.file_format == "ZARR_V3"
            srv.clear_log()
            sub = ds.variables["temp"][0:4, 0:4]
            np.testing.assert_array_equal(sub, grid[0:4, 0:4])
            range_reqs = [r for r in srv.requests if r["range"] is not None]
            assert range_reqs, f"expected Range requests for sharded Zarr v3, got {srv.requests}"


def test_dap2_and_dap4_constraint_pushdown_python_xarray_and_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    grid = np.arange(10 * 12, dtype="<f4").reshape(10, 12)
    full_bytes = grid.nbytes

    with _MockDapAndZarrServer(grid) as srv:
        # ---- DAP2 via dap2://, /thredds/dodsC/, and /erddap/griddap/ ----
        dap2_url = srv.url("/opendap/grid.nc", scheme="dap2")
        with netcdfrust.open(dap2_url) as ds:
            assert ds.file_format == "DAP2"
            assert ds.attrs["title"] == "mock-dap2"
            assert ds.variables["temp"].attrs["units"] == "degC"
            srv.clear_log()
            sub = ds.variables["temp"][2:7:2, 1:9:2]
            np.testing.assert_array_equal(sub, grid[2:7:2, 1:9:2])
            dods_reqs = [r for r in srv.requests if ".dods?" in r["target"]]
            assert len(dods_reqs) == 1
            assert "temp[2:2:6][1:2:7]" in dods_reqs[0]["target"]
            assert dods_reqs[0]["bytes"] < full_bytes

        # xarray pushdown via netcdfx alias and THREDDS URL (explicit DAP2 mode on dual-protocol mock)
        thredds_url = srv.url("/thredds/dodsC/grid.nc") + "#mode=dap2"
        with xr.open_dataset(thredds_url, engine="netcdfx", mask_and_scale=True) as xds:
            srv.clear_log()
            got = xds["temp"].isel(y=slice(1, 8, 3), x=slice(0, 6, 2)).values
            np.testing.assert_array_equal(got, grid[1:8:3, 0:6:2])
            dods_reqs = [r for r in srv.requests if ".dods?" in r["target"]]
            assert len(dods_reqs) == 1
            assert "temp[1:3:7][0:2:4]" in dods_reqs[0]["target"]

        # CLI info + header-only dump (0 .dods data requests) + subset with pushdown
        srv.clear_log()
        assert cli_main(["info", dap2_url, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["format"] == "DAP2"
        assert not any(".dods" in r["target"] for r in srv.requests)

        srv.clear_log()
        assert cli_main(["dump", dap2_url, "-h"]) == 0
        assert "float temp(y, x)" in capsys.readouterr().out
        assert not any(".dods" in r["target"] for r in srv.requests)

        sub_nc = tmp_path / "dap2_subset.nc"
        srv.clear_log()
        assert (
            cli_main(["subset", dap2_url, "-o", str(sub_nc), "-v", "temp", "-d", "y,2,7,2", "-d", "x,3,10,3"])
            == 0
        )
        _ = capsys.readouterr()
        dods_reqs = [r for r in srv.requests if ".dods?" in r["target"]]
        assert any("temp[2:2:6][3:3:9]" in r["target"] for r in dods_reqs)
        with xr.open_dataset(sub_nc, engine="netcdfrust") as xds:
            np.testing.assert_array_equal(xds["temp"].values, grid[2:7:2, 3:10:3])

        # ---- DAP4 via dap4:// and #mode=dap4 ----
        dap4_url = srv.url("/erddap/griddap/grid", scheme="dap4")
        handle4 = DapDatasetHandle.open(dap4_url)
        assert handle4.protocol == "dap4"
        assert handle4.format == "DAP4"

        with netcdfx.open(srv.url("/grid.nc") + "#mode=dap4") as ds4:
            assert ds4.file_format == "DAP4"
            assert ds4.attrs["title"] == "mock-dap4"
            srv.clear_log()
            sub4 = ds4.variables["temp"][1:6:2, 4:10:2]
            np.testing.assert_array_equal(sub4, grid[1:6:2, 4:10:2])
            dap_reqs = [r for r in srv.requests if ".dap?" in r["target"]]
            assert len(dap_reqs) == 1
            assert "dap4.ce=" in dap_reqs[0]["target"]
            assert "temp[1:2:5][4:2:8]" in urllib.parse.unquote(dap_reqs[0]["target"])
            assert dap_reqs[0]["bytes"] < full_bytes

            srv.clear_log()
            nested4 = ds4["diag/scaled"][0:4:2, 2:8:3]
            np.testing.assert_array_equal(nested4, (grid * 2.0)[0:4:2, 2:8:3])
            dap_reqs = [r for r in srv.requests if ".dap?" in r["target"]]
            assert len(dap_reqs) == 1
            assert "diag/scaled[0:2:2][2:3:5]" in urllib.parse.unquote(dap_reqs[0]["target"])

        srv.clear_log()
        assert cli_main(["dump", dap4_url, "-h", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["format"] == "DAP4"
        assert not any(".dap?" in r["target"] for r in srv.requests)

        dap4_sub_nc = tmp_path / "dap4_subset.nc"
        srv.clear_log()
        assert (
            cli_main(
                ["subset", dap4_url, "-o", str(dap4_sub_nc), "-v", "temp", "-d", "y,0,6,2", "-d", "x,2,9,2"]
            )
            == 0
        )
        _ = capsys.readouterr()
        dap_reqs = [r for r in srv.requests if ".dap?" in r["target"]]
        assert any("temp[0:2:4][2:2:8]" in urllib.parse.unquote(r["target"]) for r in dap_reqs)
        with xr.open_dataset(dap4_sub_nc, engine="netcdfrust") as xds:
            np.testing.assert_array_equal(xds["temp"].values, grid[0:6:2, 2:9:2])

        # Reject object-dtype (DAP4 String) arrays before creating output store.
        bad_zarr = tmp_path / "bad_strings.zarr"
        assert cli_main(["subset", dap4_url, "-o", str(bad_zarr), "-v", "label"]) == 1
        err_text = capsys.readouterr().err
        assert "object-dtype" in err_text
        assert not bad_zarr.exists()

        bad_nc = tmp_path / "bad_strings.nc"
        assert cli_main(["subset", dap4_url, "-o", str(bad_nc), "-v", "label"]) == 1
        assert "object-dtype" in capsys.readouterr().err
        assert not bad_nc.exists()

        # Reject multiple groups instead of silently dropping groups[1:].
        assert cli_main(["dump", dap4_url, "-h", "-g", "a,b"]) == 1
        assert "multiple groups" in capsys.readouterr().err


def test_http_zarr_query_preservation_faults_and_limits(tmp_path: pathlib.Path) -> None:
    grid = np.arange(8 * 12, dtype="<f4").reshape(8, 12)
    zarr_dir = tmp_path / "http_edge.zarr"
    _create_sample_store(zarr_dir, "zarr_v3", consolidate=True, sharded=True)
    root_json = json.loads((zarr_dir / "zarr.json").read_text(encoding="utf-8"))
    cons = {
        rel: json.loads((zarr_dir / rel / "zarr.json").read_text(encoding="utf-8"))
        for rel in ("y", "x", "temp", "mask", "sub", "sub/nested")
    }
    root_json["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": cons}
    (zarr_dir / "zarr.json").write_text(json.dumps(root_json), encoding="utf-8")

    # Query string (e.g. signed token) is preserved on all GET / Range requests.
    with _MockDapAndZarrServer(grid, zarr_root=zarr_dir) as srv:
        url = srv.url("/zarr?token=abc") + "#mode=nczarr,bytes"
        with netcdfrust.open(url) as ds:
            np.testing.assert_array_equal(ds.variables["temp"][0:4, 0:4], grid[0:4, 0:4])
        zarr_reqs = [r for r in srv.requests if r["target"].startswith("/zarr/")]
        assert zarr_reqs
        assert any(r["method"] == "GET" and r["range"] is not None for r in zarr_reqs)
        assert all(r["target"].endswith("?token=abc") for r in zarr_reqs), zarr_reqs

        # Caller max_chunk_bytes is propagated to the HTTP transport layer.
        h_lim = NczarrDatasetHandle.open_uri(srv.url("/zarr") + "#mode=nczarr,bytes", max_chunk_bytes=16)
        with pytest.raises((OSError, ValueError)):
            h_lim.read_slice("temp", [(False, 0, 4, 1), (False, 0, 4, 1)])

    # Wrong Content-Range or missing Content-Range on HTTP 206 is rejected.
    for fault in ("wrong_range", "missing_cr"):
        with _MockDapAndZarrServer(grid, zarr_root=zarr_dir, zarr_fault=fault) as srv:
            with pytest.raises((OSError, ValueError)):
                h = NczarrDatasetHandle.open_uri(srv.url("/zarr") + "#mode=nczarr,bytes")
                h.read_slice("temp", [(False, 0, 4, 1), (False, 0, 4, 1)])


def test_writer_rejects_invalid_zip_deflate_level(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "invalid.zarr.zip"
    with pytest.raises(ValueError, match="0\\.\\.=9"):
        NczarrWriterHandle.create(str(target), format="zarr_v3", zip_compression="deflate:99")
    assert not target.exists()


def test_compat_dap_and_nczarr_udt_kwargs_parity(tmp_path: pathlib.Path) -> None:
    from netcdfrust import compat

    grid = np.arange(8 * 12, dtype="<f4").reshape(8, 12)
    zarr_dir = tmp_path / "zarr_udt.zarr"
    _create_sample_store(zarr_dir, "zarr_v3", consolidate=True)
    # Add a Zarr v3 string (object-dtype) array to verify read_outer accepts UDT kwargs without TypeError.
    vlen_meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8],
        "dimension_names": ["y"],
        "data_type": "string",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "attributes": {},
    }
    (zarr_dir / "labels_vlen").mkdir()
    (zarr_dir / "labels_vlen" / "zarr.json").write_text(json.dumps(vlen_meta), encoding="utf-8")
    root_meta = json.loads((zarr_dir / "zarr.json").read_text(encoding="utf-8"))
    if "consolidated_metadata" in root_meta:
        root_meta["consolidated_metadata"]["metadata"]["labels_vlen"] = vlen_meta
        (zarr_dir / "zarr.json").write_text(json.dumps(root_meta), encoding="utf-8")

    with _MockDapAndZarrServer(grid, zarr_root=zarr_dir) as srv:
        dap4_url = srv.url("/grid.nc") + "#mode=dap4"
        expected_labels = [f"row-{i}" for i in range(grid.shape[0])]
        with compat.Dataset(dap4_url, "r") as ds:
            assert list(ds.variables["label"][:]) == expected_labels
            assert list(ds.variables["label"][1:3]) == ["row-1", "row-2"]
            assert list(ds.variables["label"][[3, 0]]) == ["row-3", "row-0"]

        dh = DapDatasetHandle.open(dap4_url)
        assert (
            list(dh.read_variable("label", decode_complex=False, compound_mode="structured", enum_mode="int"))
            == expected_labels
        )
        assert list(
            dh.read_outer(
                "label",
                [("s", 1, 3, 1)],
                decode_complex=False,
                compound_mode="structured",
                enum_mode="int",
            )
        ) == ["row-1", "row-2"]
        with pytest.raises(ValueError, match="enum_mode"):
            dh.read_outer("label", [("s", 0, 2, 1)], enum_mode="bad")

        zarr_url = f"file://{zarr_dir}#mode=nczarr,file"
        with compat.Dataset(zarr_url, "r") as zds:
            np.testing.assert_array_equal(zds.variables["temp"][0:2, 0:3], grid[0:2, 0:3])
            assert list(zds.variables["labels_vlen"][0:2]) == ["", ""]

        zh = NczarrDatasetHandle.open_uri(zarr_url)
        np.testing.assert_array_equal(
            zh.read_outer(
                "temp",
                [("s", 0, 2, 1), ("s", 0, 3, 1)],
                decode_complex=False,
                compound_mode="structured",
                enum_mode="int",
            ),
            grid[0:2, 0:3],
        )
        with pytest.raises(ValueError, match="compound_mode"):
            zh.read_variable("temp", compound_mode="bad")


def test_writer_num_threads_validation_and_bit_for_bit_parity(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="num_threads"):
        NczarrWriterHandle.create(str(tmp_path / "bad_threads.zarr"), format="zarr_v3", num_threads=0)

    arr = np.arange(32 * 16, dtype="<f8").reshape(32, 16)
    labels = [f"label-{i:04d}" for i in range(64)]

    def _write_store(dst: pathlib.Path, num_threads: int | None) -> dict[str, bytes]:
        w = NczarrWriterHandle.create(
            str(dst),
            format="zarr_v3",
            consolidate=False,
            separator="/",
            num_threads=num_threads,
        )
        w.define_dimension("", "y", 32)
        w.define_dimension("", "x", 16)
        w.define_dimension("", "s", 64)
        w.define_variable(
            "",
            "temp",
            "f8",
            ["y", "x"],
            chunk_shape=[4, 8],
            codecs=[{"name": "gzip", "level": 4}],
        )
        w.write_variable("temp", arr.tobytes())
        w.define_variable(
            "",
            "sharded",
            "f8",
            ["y", "x"],
            chunk_shape=[4, 8],
            shard_shape=[16, 16],
            codecs=[{"name": "gzip", "level": 4}],
        )
        w.write_variable("sharded", arr.tobytes())
        w.define_variable(
            "",
            "names",
            "str",
            ["s"],
            chunk_shape=[8],
            codecs=[{"name": "gzip", "level": 4}],
        )
        w.write_variable_strings("names", labels)
        w.finish()
        return {str(p.relative_to(dst)): p.read_bytes() for p in sorted(dst.rglob("*")) if p.is_file()}

    serial_dir = tmp_path / "serial.zarr"
    parallel_dir = tmp_path / "parallel.zarr"
    serial_files = _write_store(serial_dir, 1)
    parallel_files = _write_store(parallel_dir, 4)
    assert serial_files == parallel_files

    h = NczarrDatasetHandle.open_uri(f"file://{parallel_dir}#mode=nczarr,file")
    np.testing.assert_array_equal(h.read_variable("temp"), arr)
    np.testing.assert_array_equal(h.read_variable("sharded"), arr)
    assert list(h.read_variable("names")) == labels
