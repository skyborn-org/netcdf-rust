from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import _formats, dataset, remote, xarray_plugin
from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset
from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint, NetcdfRustDataStore

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "hdf4"


def _unpack_fixture(tmp_path: Path, name: str) -> Path:
    src = FIXTURE_DIR / f"{name}.hdf.gz"
    dst = tmp_path / f"{name}.hdf"
    dst.write_bytes(gzip.decompress(src.read_bytes()))
    return dst


def test_hdf4_ceres_schema_and_calibration(tmp_path: Path) -> None:
    path = _unpack_fixture(tmp_path, "ceres_like")

    with netcdfrust.open(path) as ds:
        assert ds.file_format == "HDF4"
        assert ds.data_model == "NETCDF4"
        assert ds.disk_format == "HDF4"
        assert ds.attrs["title"] == "CERES-like HDF4-SD oracle"
        assert int(ds.attrs["version"]) == 42
        assert float(ds.attrs["global_scale"]) == 1.25

        lat = ds["lat"][:]
        lon = ds["lon"][:]
        np.testing.assert_array_equal(lat, np.array([-60.0, -20.0, 20.0, 60.0], dtype=np.float32))
        np.testing.assert_array_equal(
            lon, np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float32)
        )

        toa = ds["toa_lw"][:]
        assert toa.shape == (4, 6)
        assert toa[0, 0] == -999.0
        assert toa[0, 1] == 102.5

    with Dataset(path, "r") as nc:
        assert nc.data_model == "NETCDF4"
        assert nc.disk_format == "HDF4"

        packed = nc.variables["packed_i2"]
        masked = packed[:]
        raw_i2 = np.array([i * 10 - 50 if i != 5 else -32768 for i in range(24)], dtype=np.int16).reshape(
            4, 6
        )
        expected = np.ma.masked_where(raw_i2 == -32768, raw_i2.astype(np.float64) * 0.01 + 273.15)
        np.testing.assert_array_equal(np.ma.getmaskarray(masked), np.ma.getmaskarray(expected))
        np.testing.assert_allclose(masked.compressed(), expected.compressed(), rtol=1e-11, atol=1e-12)

        packed.set_auto_maskandscale(False)
        np.testing.assert_array_equal(packed[:], raw_i2)

    with xr.open_dataset(path, engine="netcdf-rust") as xds:
        expected_vals = np.where(raw_i2 == -32768, np.nan, raw_i2.astype(np.float64) * 0.01 + 273.15)
        np.testing.assert_allclose(
            xds["packed_i2"].values, expected_vals, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_hdf4_gzip_stream_and_mfdataset(tmp_path: Path) -> None:
    gz_path = FIXTURE_DIR / "ceres_like.hdf.gz"
    with netcdfrust.open(gz_path) as ds:
        assert ds.file_format == "HDF4"
        assert ds["toa_lw"].shape == (4, 6)

    p1 = _unpack_fixture(tmp_path, "ceres_like")
    p2 = tmp_path / "ceres_copy.hdf"
    p2.write_bytes(p1.read_bytes())
    with xr.open_mfdataset([p1, p2], engine="netcdf-rust", concat_dim="ens", combine="nested") as mf:
        assert mf["toa_lw"].shape == (2, 4, 6)


def test_hdf4_little_endian_linked_codecs_chunked_and_vgroups(tmp_path: Path) -> None:
    le_path = _unpack_fixture(tmp_path, "litend")
    with netcdfrust.open(le_path) as ds:
        expected_f4 = np.array([i * 1.25 - 3.5 for i in range(12)], dtype=np.float32).reshape(3, 4)
        expected_i4 = np.array(
            [(1 if i % 2 == 0 else -1) * (100000 + i * 77) for i in range(12)], dtype=np.int32
        ).reshape(3, 4)
        np.testing.assert_array_equal(ds["le_f4"][:], expected_f4)
        np.testing.assert_array_equal(ds["le_i4"][:], expected_i4)

    linked_path = _unpack_fixture(tmp_path, "linked")
    with netcdfrust.open(linked_path) as ds:
        expected_linked = np.array(
            [t * 100 + j - 50 for t in range(4) for j in range(5)], dtype=np.int32
        ).reshape(4, 5)
        np.testing.assert_array_equal(ds["unlim_a"][:], expected_linked)
        np.testing.assert_array_equal(ds["unlim_a"][1:4:2, ::2], expected_linked[1:4:2, ::2])

    codecs_path = _unpack_fixture(tmp_path, "codecs")
    with netcdfrust.open(codecs_path) as ds:
        expected_rle = np.array([77 if i < 20 else (i % 13 + 3) for i in range(48)], dtype=np.uint8).reshape(
            6, 8
        )
        expected_nbit = np.array([i * 19 - 450 for i in range(48)], dtype=np.int32).reshape(6, 8)
        expected_skp = np.array([(i % 5) * 1.5 - 2.25 for i in range(48)], dtype=np.float32).reshape(6, 8)
        expected_def = np.array([i * 0.125 - 1.5 for i in range(48)], dtype=np.float64).reshape(6, 8)
        np.testing.assert_array_equal(ds["rle_u8"][:], expected_rle)
        np.testing.assert_array_equal(ds["nbit_i32"][:], expected_nbit)
        np.testing.assert_array_equal(ds["skp_f4"][:], expected_skp)
        np.testing.assert_array_equal(ds["def_f8"][:], expected_def)

    chunked_path = _unpack_fixture(tmp_path, "chunked")
    with netcdfrust.open(chunked_path) as ds:
        sp = ds["chunk_sparse_f4"][:]
        assert sp[0, 0] == 10.0
        assert sp[0, 5] == -888.0
        assert sp[5, 7] == 57.0
        sub_sp = ds["chunk_sparse_f4"][::2, 1:7:2]
        np.testing.assert_array_equal(sub_sp, sp[::2, 1:7:2])

        cd = ds["chunk_deflate_i4"][:]
        expected_cd = np.array([i * 3 - 40 for i in range(192)], dtype=np.int32).reshape(4, 6, 8)
        np.testing.assert_array_equal(cd, expected_cd)
        np.testing.assert_array_equal(ds["chunk_deflate_i4"][1::2, 1:5:2, ::3], expected_cd[1::2, 1:5:2, ::3])

        cr = ds["chunk_rle_u1"][:]
        expected_cr = np.array([(i // 4) * 11 + 5 for i in range(36)], dtype=np.uint8).reshape(6, 6)
        np.testing.assert_array_equal(cr, expected_cr)

    vg_path = _unpack_fixture(tmp_path, "vgroups")
    expected_nested = np.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]], dtype=np.float64)
    with netcdfrust.open(vg_path) as ds:
        assert "nested_var" in ds.variables
        assert "obs" in ds.groups
        assert "level1" in ds["obs"].groups
        np.testing.assert_array_equal(ds["nested_var"][:], expected_nested)
        np.testing.assert_array_equal(ds["nested_var"][:], ds["/obs/level1/nested_var"][:])

    with Dataset(vg_path, "r") as nc:
        assert "nested_var" in nc.variables
        np.testing.assert_array_equal(nc.variables["nested_var"][:], expected_nested)

    with xr.open_dataset(vg_path, engine="netcdf-rust") as xds:
        assert "nested_var" in xds.data_vars
        np.testing.assert_allclose(
            xds["nested_var"].values, expected_nested, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_hdf4_non_sds_diagnostic_and_scan(tmp_path: Path) -> None:
    non_sds = _unpack_fixture(tmp_path, "non_sds")
    with pytest.raises(Exception, match="Scientific Data Sets"):
        netcdfrust.open(non_sds)

    rep = netcdfrust.scan_file(str(non_sds))
    payload = json.loads(rep["json"])
    assert payload["format"] == "HDF4"
    assert all(ev["kind"] != "invalid_magic" for ev in payload["events"])

    ceres = _unpack_fixture(tmp_path, "ceres_like")
    rep_ok = netcdfrust.scan_file(str(ceres))
    payload_ok = json.loads(rep_ok["json"])
    assert payload_ok["format"] == "HDF4"
    assert rep_ok["exit_code"] == 0


def test_hdf4_readonly_guards_and_cli_repack(tmp_path: Path) -> None:
    ceres = _unpack_fixture(tmp_path, "ceres_like")

    for bad_mode in ("r+", "a"):
        with pytest.raises(PermissionError, match="NC_EPERM"):
            Dataset(ceres, bad_mode)

    with pytest.raises(PermissionError, match="NC_EPERM"):
        netcdfrust.to_netcdf(xr.Dataset({"x": (("d",), [1.0])}), ceres, mode="a")

    with pytest.raises(PermissionError, match="NC_EPERM"):
        netcdfrust._netcdfrust_rs.Nc4Editor.open(str(ceres))

    repacked = tmp_path / "ceres_repack.nc4"
    subset_out = tmp_path / "ceres_sub.nc"
    assert cli_main(["info", str(ceres)]) == 0
    assert cli_main(["dump", str(ceres)]) == 0
    assert cli_main(["stats", str(ceres)]) == 0
    assert cli_main(["subset", str(ceres), "-o", str(subset_out), "-v", "toa_lw", "-d", "lat,1,3,1"]) == 0
    assert cli_main(["repack", str(ceres), "-o", str(repacked)]) == 0

    with netcdfrust.open(repacked) as out_ds:
        assert out_ds.file_format == "NETCDF4"
        assert out_ds["toa_lw"].shape == (4, 6)
        assert out_ds["toa_lw"][0, 1] == 102.5


def test_hdf4_partial_axis_slices(tmp_path: Path) -> None:
    ceres = _unpack_fixture(tmp_path, "ceres_like")
    with netcdfrust.open(ceres) as ds:
        full = ds["toa_lw"][:]
        np.testing.assert_array_equal(ds["toa_lw"][:, 1:4], full[:, 1:4])
        np.testing.assert_array_equal(ds["toa_lw"][1:3, :], full[1:3, :])
        np.testing.assert_array_equal(ds["toa_lw"][:, ::2], full[:, ::2])

    linked = _unpack_fixture(tmp_path, "linked")
    with netcdfrust.open(linked) as ds:
        full = ds["unlim_a"][:]
        np.testing.assert_array_equal(ds["unlim_a"][:, 1:4], full[:, 1:4])
        np.testing.assert_array_equal(ds["unlim_a"][1:3, :], full[1:3, :])
        np.testing.assert_array_equal(ds["unlim_a"][:, ::2], full[:, ::2])


class _SeekableBytesStream:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        return self._buf.seek(offset, whence)

    def tell(self) -> int:
        return self._buf.tell()


class _MockFsspecFs:
    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = blobs

    def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
        return self._blobs[path][start:end]


class _MockFsspecFile:
    def __init__(self, fs: _MockFsspecFs, path: str, size: int) -> None:
        self.fs = fs
        self.path = path
        self.size = size


def test_hdf4_xarray_zero_config_open_and_mfdataset(tmp_path: Path) -> None:
    p1 = _unpack_fixture(tmp_path, "ceres_like")
    p2 = tmp_path / "ceres_copy.hdf4"
    p2.write_bytes(p1.read_bytes())

    with xr.open_dataset(p1, engine="netcdf-rust") as expected, xr.open_dataset(p1) as xds:
        assert xds["toa_lw"].shape == (4, 6)
        xr.testing.assert_identical(xds, expected)

    with xr.open_dataset(p2) as xds4:
        assert xds4["toa_lw"].shape == (4, 6)

    gz_path = FIXTURE_DIR / "ceres_like.hdf.gz"
    with xr.open_dataset(gz_path) as xds_gz:
        assert xds_gz["toa_lw"].shape == (4, 6)

    with xr.open_mfdataset([p1, p2], concat_dim="ens", combine="nested") as mf:
        assert mf["toa_lw"].shape == (2, 4, 6)


def test_hdf4_guess_can_open_paths_urls_streams_and_negatives(tmp_path: Path) -> None:
    ep = NetcdfRustBackendEntrypoint()
    raw = _unpack_fixture(tmp_path, "ceres_like").read_bytes()
    assert raw[:4] == _formats.HDF4_MAGIC == b"\x0e\x03\x13\x01"

    for suffix in (".hdf", ".hdf4", ".hdf.gz", ".hdf4.gz", ".hdf.zst", ".hdf4.zst"):
        local_path = tmp_path / f"sample{suffix}"
        assert ep.guess_can_open(local_path) is True
        assert ep.guess_can_open(str(local_path)) is True
        assert ep.guess_can_open(f"https://example.org/data/sample{suffix}") is True
        assert ep.guess_can_open(f"https://example.org/data/sample{suffix}?token=abc#frag") is True
        assert ep.guess_can_open(f"s3://bucket/prefix/sample{suffix}") is True

    assert ep.guess_can_open(raw) is True
    assert ep.guess_can_open(bytearray(raw)) is True
    assert ep.guess_can_open(memoryview(raw)) is True
    assert ep.guess_can_open(io.BytesIO(raw)) is True

    stream = _SeekableBytesStream(raw)
    assert ep.guess_can_open(stream) is True
    assert stream.tell() == 0

    fs = _MockFsspecFs({"bucket/ceres_like": raw})
    fsspec_file = _MockFsspecFile(fs, "bucket/ceres_like", len(raw))
    assert ep.guess_can_open(fsspec_file) is True

    extensionless = tmp_path / "ceres_no_ext"
    extensionless.write_bytes(raw)
    assert ep.guess_can_open(extensionless) is True

    bad_file = tmp_path / "unknown.bin"
    bad_file.write_bytes(b"NOT_A_SUPPORTED_FORMAT_PAYLOAD")
    assert ep.guess_can_open(bad_file) is False
    assert ep.guess_can_open(b"NOT_HDF4_MAGIC") is False
    assert ep.guess_can_open(io.BytesIO(b"NOT_HDF4_MAGIC")) is False
    assert ep.guess_can_open("https://example.org/data/readme.txt") is False


def test_hdf4_compressed_archive_routing_in_datastore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gz_path = FIXTURE_DIR / "ceres_like.hdf.gz"
    store = NetcdfRustDataStore(gz_path)
    try:
        assert store._source_path is None
        assert store._source_spec is not None
        assert store._source_spec[0] == "archive"
    finally:
        store.close()

    routed_paths: list[str] = []

    class _DummyHandle:
        format = "HDF4"

        def group_metadata(self, **_kwargs: Any) -> tuple[list[Any], list[Any], dict[str, Any], list[Any]]:
            return [], [], {}, []

        def close(self) -> None:
            pass

    def _fake_open_handle_resolved(filename_or_obj: Any, **_kwargs: Any) -> tuple[_DummyHandle, None]:
        routed_paths.append(os.fspath(filename_or_obj))
        return _DummyHandle(), None

    def _fail_acquire_pinned(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Compressed HDF4 path must route through archive path, not FileHandlePool")

    monkeypatch.setattr(xarray_plugin, "_open_handle_resolved", _fake_open_handle_resolved)
    monkeypatch.setattr(xarray_plugin._POOL, "acquire_pinned", _fail_acquire_pinned)

    for suffix in (".hdf.gz", ".hdf4.gz", ".hdf.zst", ".hdf4.zst"):
        candidate = tmp_path / f"sample{suffix}"
        ds_store = NetcdfRustDataStore(candidate)
        assert ds_store._source_path is None
        assert ds_store._source_spec is not None
        assert ds_store._source_spec[0] == "archive"
        ds_store.close()

    assert len(routed_paths) == 4


def test_hdf4_remote_nczarr_fast_path_skips_os_path_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_exists(_path: Any) -> bool:
        raise AssertionError("os.path.exists should not be called for .hdf/.hdf4 fast-path")

    monkeypatch.setattr(os.path, "exists", _fail_exists)
    assert remote.is_nczarr_uri_or_path("/nonexistent/ceres_like.hdf") is False
    assert remote.is_nczarr_uri_or_path("/nonexistent/ceres_like.hdf4") is False
    assert remote.is_nczarr_uri_or_path(Path("/nonexistent/CERES_LIKE.HDF4")) is False


def test_format_registry_parity_description_and_lazy_imports() -> None:
    expected = frozenset({".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".he5", ".hdf", ".hdf4"})
    assert _formats.SUPPORTED_EXTENSIONS == expected
    assert dataset._NETCDF_FAST_EXTS == expected
    assert remote._NETCDF_FAST_EXTS == expected
    assert xarray_plugin._NETCDF_EXTENSIONS == expected
    assert dataset._NETCDF_FAST_EXTS is _formats.SUPPORTED_EXTENSIONS
    assert remote._NETCDF_FAST_EXTS is _formats.SUPPORTED_EXTENSIONS
    assert xarray_plugin._NETCDF_EXTENSIONS is _formats.SUPPORTED_EXTENSIONS

    for suffix in (".hdf.gz", ".hdf4.gz", ".hdf.zst", ".hdf4.zst"):
        assert suffix in _formats.COMPRESSED_SUFFIXES
        assert suffix in xarray_plugin._COMPRESSED_NETCDF_SUFFIXES

    desc = NetcdfRustBackendEntrypoint.description
    assert "HDF4" in desc
    assert ".hdf" in desc
    assert ".hdf4" in desc

    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, netcdfrust._formats as f; "
                "forbidden = {'numpy', 'xarray', 'asyncio', 'urllib', 'fsspec', 'obstore'}; "
                "loaded = sorted(m for m in forbidden if m in sys.modules); "
                "assert not loaded, f'unexpected imports: {loaded}'; "
                "assert f.HDF4_MAGIC == b'\\x0e\\x03\\x13\\x01'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
