"""End-to-end tests for transparent compressed streams and archive containers."""

from __future__ import annotations

import gzip
import io
import struct
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import list_archive_members
from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint


def _build_cdf1(values: list[float], *, var_name: str = "temp") -> bytes:
    buf = bytearray()

    def pad() -> None:
        while len(buf) % 4 != 0:
            buf.append(0)

    def push_str(text: str) -> None:
        raw = text.encode("utf-8")
        buf.extend(struct.pack(">I", len(raw)))
        buf.extend(raw)
        pad()

    buf.extend(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))  # numrecs
    buf.extend(struct.pack(">II", 10, 1))  # dim_list
    push_str("x")
    buf.extend(struct.pack(">I", len(values)))
    buf.extend(struct.pack(">II", 0, 0))  # empty gatt_list
    buf.extend(struct.pack(">II", 11, 1))  # var_list
    push_str(var_name)
    buf.extend(struct.pack(">II", 1, 0))
    buf.extend(struct.pack(">II", 0, 0))  # empty vatt_list
    buf.extend(struct.pack(">II", 5, len(values) * 4))  # NC_FLOAT
    begin_pos = len(buf)
    buf.extend(struct.pack(">I", 0))
    data_start = len(buf)
    struct.pack_into(">I", buf, begin_pos, data_start)
    for v in values:
        buf.extend(struct.pack(">f", v))
    return bytes(buf)


def _zstd_raw_frame(payload: bytes) -> bytes:
    """Build a minimal valid RFC 8878 Zstandard frame using raw blocks."""
    out = bytearray(struct.pack("<I", 0xFD2FB528))
    n = len(payload)
    if n < 256:
        out.append(0x20)  # single_segment, 1-byte FCS
        out.append(n)
    elif n <= 65791:
        out.append(0x60)  # single_segment, 2-byte FCS
        out.extend(struct.pack("<H", n - 256))
    else:
        out.append(0xA0)  # single_segment, 4-byte FCS
        out.extend(struct.pack("<I", n))
    if n == 0:
        out.extend(struct.pack("<I", 1)[:3])
    else:
        off = 0
        while off < n:
            chunk = payload[off : off + 131072]
            last = 1 if off + len(chunk) == n else 0
            hdr = last | (len(chunk) << 3)
            out.extend(struct.pack("<I", hdr)[:3])
            out.extend(chunk)
            off += len(chunk)
    return bytes(out)


def _zstd_seekable(payload: bytes, frame_size: int = 16) -> bytes:
    out = bytearray()
    entries: list[tuple[int, int]] = []
    for off in range(0, len(payload), frame_size):
        chunk = payload[off : off + frame_size]
        frame = _zstd_raw_frame(chunk)
        entries.append((len(frame), len(chunk)))
        out.extend(frame)
    body_len = len(entries) * 8 + 9
    out.extend(struct.pack("<II", 0x184D2A5E, body_len))
    for c_len, d_len in entries:
        out.extend(struct.pack("<II", c_len, d_len))
    out.extend(struct.pack("<IBI", len(entries), 0, 0x8F92EAB1))
    return bytes(out)


def test_gzip_zstd_and_seekable_zstd_open_and_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vals = [1.5, 2.5, 3.5, 4.5, 5.5]
    raw = _build_cdf1(vals)
    expected = np.array(vals, dtype=np.float32)

    gz_path = tmp_path / "data.nc.gz"
    gz_path.write_bytes(gzip.compress(raw))
    zst_path = tmp_path / "data.nc.zst"
    zst_path.write_bytes(_zstd_raw_frame(raw))
    seek_path = tmp_path / "seek.nc.zst"
    seek_path.write_bytes(_zstd_seekable(raw, frame_size=24))

    entry = NetcdfRustBackendEntrypoint()
    assert entry.guess_can_open(gz_path)
    assert entry.guess_can_open(zst_path)
    assert entry.guess_can_open(seek_path)
    assert entry.guess_can_open(io.BytesIO(gzip.compress(raw)))

    for p in (gz_path, zst_path, seek_path):
        with netcdfrust.open(p) as ds:
            np.testing.assert_array_equal(ds["temp"][:], expected)
        with xr.open_dataset(p, engine="netcdf-rust") as xds:
            np.testing.assert_array_equal(xds["temp"].values, expected)

    # Explicit byte limit and env var guard both reject oversized compressed streams,
    # including through xarray without member= or :: syntax.
    with pytest.raises(ValueError):
        netcdfrust.open(gz_path, max_archive_bytes=16)
    with pytest.raises(ValueError):
        xr.open_dataset(gz_path, engine="netcdf-rust", max_archive_bytes=16)

    monkeypatch.setenv("NETCDFRUST_MAX_ARCHIVE_BYTES", "16")
    with pytest.raises(ValueError):
        netcdfrust.open(zst_path)
    with pytest.raises(ValueError):
        xr.open_dataset(gz_path, engine="netcdf-rust")


def test_zip_and_tar_containers_member_selection_and_security(tmp_path: Path) -> None:
    raw_a = _build_cdf1([1.0, 2.0, 3.0])
    raw_b = _build_cdf1([10.0, 20.0, 30.0])

    zip_store = tmp_path / "store.zip"
    with zipfile.ZipFile(zip_store, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("notes.txt", b"hello")
        zf.writestr("dir/a.nc", raw_a)

    members = list_archive_members(str(zip_store))
    assert any(m["name"] == "dir/a.nc" and m["is_zero_copy"] for m in members)
    entry = NetcdfRustBackendEntrypoint()
    assert entry.guess_can_open(zip_store)
    with xr.open_dataset(zip_store, engine="netcdf-rust") as xds:
        np.testing.assert_array_equal(xds["temp"].values, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    zip_multi = tmp_path / "multi.zip"
    with zipfile.ZipFile(zip_multi, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.nc", raw_a)
        zf.writestr("b.nc", raw_b)

    with pytest.raises(ValueError):
        netcdfrust.open(zip_multi)
    spec = f"{zip_multi}::b.nc"
    assert entry.guess_can_open(spec)
    with xr.open_dataset(spec, engine="netcdf-rust") as xds:
        np.testing.assert_array_equal(xds["temp"].values, np.array([10.0, 20.0, 30.0], dtype=np.float32))
    with xr.open_dataset(zip_multi, engine="netcdf-rust", member="a.nc") as xds:
        np.testing.assert_array_equal(xds["temp"].values, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # Plain tar, tar.gz, tar.zst
    tar_path = tmp_path / "bundle.tar"
    tgz_path = tmp_path / "bundle.tar.gz"
    tzst_path = tmp_path / "bundle.tar.zst"
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tf:
        info_txt = tarfile.TarInfo("README.txt")
        info_txt.size = 3
        tf.addfile(info_txt, io.BytesIO(b"doc"))
        info_nc = tarfile.TarInfo("sub/a.nc")
        info_nc.size = len(raw_a)
        tf.addfile(info_nc, io.BytesIO(raw_a))

    tar_bytes = tar_path.read_bytes()
    tgz_path.write_bytes(gzip.compress(tar_bytes))
    tzst_path.write_bytes(_zstd_raw_frame(tar_bytes))

    for p in (tar_path, tgz_path, tzst_path):
        assert entry.guess_can_open(p)
        with xr.open_dataset(p, engine="netcdf-rust") as xds:
            np.testing.assert_array_equal(xds["temp"].values, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # Unrelated zip without NetCDF/members fails guess_can_open gracefully on corrupt bytes.
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("../escape.nc", raw_a)
    assert not entry.guess_can_open(evil_zip)
    with pytest.raises(ValueError):
        netcdfrust.open(evil_zip)


def test_plain_tar_with_nc4_first_member(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).resolve().parent.parent / "testdata" / "netcdf4"
    nc4_a = (fixtures_dir / "nc4_basic.nc").read_bytes()
    nc4_b = (fixtures_dir / "nc4_scalar_variable.nc").read_bytes()
    with netcdfrust.open(fixtures_dir / "nc4_basic.nc") as ref_a:
        expected_a_vars = sorted(ref_a.variables)
    with netcdfrust.open(fixtures_dir / "nc4_scalar_variable.nc") as ref_b:
        expected_b_vars = sorted(ref_b.variables)

    entry = NetcdfRustBackendEntrypoint()
    single_tar = tmp_path / "single_nc4.tar"
    with tarfile.open(single_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
        info = tarfile.TarInfo("inner.nc")
        info.size = len(nc4_a)
        tf.addfile(info, io.BytesIO(nc4_a))

    members = list_archive_members(str(single_tar))
    assert len(members) == 1
    assert members[0]["name"] == "inner.nc"
    assert members[0]["method"] == "tar"

    spec = f"{single_tar}::inner.nc"
    assert entry.guess_can_open(single_tar)
    assert entry.guess_can_open(spec)
    with netcdfrust.open(single_tar) as ds:
        assert sorted(ds.variables) == expected_a_vars
    with netcdfrust.open(spec) as ds:
        assert sorted(ds.variables) == expected_a_vars
    with xr.open_dataset(single_tar, engine="netcdf-rust") as xds:
        assert sorted(xds.data_vars) == [v for v in expected_a_vars if v not in xds.coords]
    with xr.open_dataset(spec, engine="netcdf-rust") as xds:
        assert sorted(xds.data_vars) == [v for v in expected_a_vars if v not in xds.coords]
    with xr.open_dataset(single_tar, engine="netcdf-rust", member="inner.nc") as xds:
        assert sorted(xds.data_vars) == [v for v in expected_a_vars if v not in xds.coords]

    multi_tar = tmp_path / "multi_nc4.tar"
    with tarfile.open(multi_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
        for name, payload in (("first.nc", nc4_a), ("second.nc", nc4_b)):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    with pytest.raises(ValueError):
        netcdfrust.open(multi_tar)
    with netcdfrust.open(f"{multi_tar}::second.nc") as ds:
        assert sorted(ds.variables) == expected_b_vars
