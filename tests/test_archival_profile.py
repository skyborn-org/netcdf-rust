"""Tests for Issue #321 (profile='archival_nc4_classic') and Issue #346 (pure dim layout)."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import os
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

import netcdfrust as ncr


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _iter_ohdr_messages(raw: bytes, header_addr: int) -> Iterator[tuple[int, bytes]]:
    assert raw[header_addr : header_addr + 4] == b"OHDR"
    assert raw[header_addr + 4] == 2
    flags = raw[header_addr + 5]
    size_width = 1 << (flags & 0x03)
    hdr_len = 6 if (flags & 0x04) != 0 else 4
    pos = header_addr + 6
    if (flags & 0x20) != 0:
        pos += 16
    if (flags & 0x10) != 0:
        pos += 4
    chunk0_len = int.from_bytes(raw[pos : pos + size_width], "little")
    pos += size_width
    chunks = [(pos, pos + chunk0_len)]
    while chunks:
        cur, end = chunks.pop(0)
        while cur + hdr_len <= end:
            type_id = raw[cur]
            msg_size = int.from_bytes(raw[cur + 1 : cur + 3], "little")
            payload = raw[cur + hdr_len : cur + hdr_len + msg_size]
            if type_id == 0x10:
                cont_addr, cont_size = struct.unpack("<QQ", payload[:16])
                assert raw[cont_addr : cont_addr + 4] == b"OCHK"
                chunks.append((cont_addr + 4, cont_addr + cont_size - 4))
            else:
                yield type_id, payload
            cur += hdr_len + msg_size


def _parse_ohdr_contiguous_layout(raw: bytes, header_addr: int) -> tuple[int, int]:
    for type_id, payload in _iter_ohdr_messages(raw, header_addr):
        if type_id == 0x08:
            assert payload[0] == 3
            assert payload[1] == 1
            data_addr, data_size = struct.unpack("<QQ", payload[2:18])
            return data_addr, data_size
    raise AssertionError("contiguous layout message not found in OHDR")


def _find_hard_link_addr(raw: bytes, group_addr: int, target_name: str) -> int:
    for type_id, payload in _iter_ohdr_messages(raw, group_addr):
        if type_id == 0x06 and payload[0] == 1:
            lflags = payload[1]
            p = 2
            if (lflags & 0x08) != 0:
                p += 1
            if (lflags & 0x04) != 0:
                p += 8
            if (lflags & 0x10) != 0:
                p += 1
            name_size_width = 1 << (lflags & 0x03)
            name_len = int.from_bytes(payload[p : p + name_size_width], "little")
            p += name_size_width
            lname = payload[p : p + name_len].decode("utf-8")
            p += name_len
            if (lflags & 0x08) == 0 and lname == target_name:
                return int.from_bytes(payload[p : p + 8], "little")
    raise AssertionError(f"hard link {target_name!r} not found")


def test_pure_dimension_scale_layout_and_external_tools(tmp_path: pathlib.Path) -> None:
    ds = {
        "dims": {"y": 3},
        "vars": {"tas": (("y",), np.array([1.0, 2.0, 3.0], dtype=np.float32))},
    }
    out_path = tmp_path / "pure_dim.nc"
    ncr.to_netcdf(ds, out_path, format="NETCDF4_CLASSIC", profile="archival_nc4_classic")

    raw = out_path.read_bytes()
    with ncr.compat.Dataset(out_path, "r") as nc:
        assert nc.data_model == "NETCDF4_CLASSIC"
        assert "_NCProperties" not in nc.ncattrs()
        assert "_nc3_strict" not in nc.ncattrs()
        np.testing.assert_allclose(nc.variables["tas"][:], [1.0, 2.0, 3.0])

    # _NCProperties and _nc3_strict live in the HDF5 root object header (hidden at NetCDF API level).
    assert b"_NCProperties" in raw
    assert b"version=2," in raw
    assert b"_nc3_strict" in raw

    # Verify superblock v2 and /y unallocated contiguous Data Size = 12 (3 * 4).
    assert raw[8] == 2, f"expected superblock v2, got {raw[8]}"
    root_addr = struct.unpack("<Q", raw[36:44])[0]
    assert (raw[root_addr + 5] & 0x04) != 0, "expected creation-order tracking flag"
    y_addr = _find_hard_link_addr(raw, root_addr, "y")
    data_addr, data_size = _parse_ohdr_contiguous_layout(raw, y_addr)
    assert data_addr == 0xFFFF_FFFF_FFFF_FFFF
    assert data_size == 12

    # Also verify via optional HDF5 CLI oracle tools when present in PATH.
    for tool in ("h5repack", "h5copy", "h5stat", "h5dump"):
        exe = shutil.which(tool)
        if exe is None:
            continue
        if tool == "h5repack":
            repacked_path = tmp_path / "repacked.nc"
            cmd = [exe, str(out_path), str(repacked_path)]
        elif tool == "h5copy":
            cmd = [exe, "-i", str(out_path), "-o", str(tmp_path / "copied.nc"), "-s", "/y", "-d", "/y"]
        else:
            cmd = [exe, str(out_path)]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "HDF5-DIAG" not in res.stderr
        if tool == "h5repack":
            # Verify h5repack output has valid HDF5 payload (h5repack does not rewrite
            # NetCDF-4 compound REFERENCE_LIST dataset-region references).
            h5dump_exe = shutil.which("h5dump")
            if h5dump_exe is not None:
                dump_repacked = subprocess.run(
                    [h5dump_exe, "-d", "/tas", str(repacked_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                assert "HDF5-DIAG" not in dump_repacked.stderr
                assert "1, 2, 3" in dump_repacked.stdout
        elif tool == "h5dump":
            assert "_NCProperties" in res.stdout and "version=2," in res.stdout
            assert "_nc3_strict" in res.stdout


def test_archival_nc4_classic_roundtrip_and_deterministic_sha256(tmp_path: pathlib.Path) -> None:
    arr = (np.arange(16 * 32 * 64, dtype=np.float32).reshape(16, 32, 64) * 0.125) + 273.15
    ds = {
        "dims": {"time": 16, "lat": 32, "lon": 64},
        "attrs": {"title": "Archival test", "Conventions": "CF-1.10"},
        "vars": {
            "lat": (("lat",), np.linspace(-90.0, 90.0, 32, dtype=np.float32), {"units": "degrees_north"}),
            "lon": (("lon",), np.linspace(0.0, 354.375, 64, dtype=np.float32), {"units": "degrees_east"}),
            "tas": (("time", "lat", "lon"), arr, {"units": "K"}),
        },
    }
    enc = {
        "tas": {
            "chunksizes": (8, 16, 32),
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "fletcher32": True,
        }
    }

    p1 = tmp_path / "arch_1.nc"
    p2 = tmp_path / "arch_2.nc"
    rep1 = ncr.to_netcdf(
        ds,
        p1,
        encoding=enc,
        unlimited_dims=["time"],
        profile="archival_nc4_classic",
        atomic=True,
        verify_on_close=True,
    )
    rep2 = ncr.to_netcdf(
        ds,
        p2,
        encoding=enc,
        unlimited_dims=["time"],
        profile="archival_nc4_classic",
        atomic=True,
        verify_on_close=True,
    )
    assert rep1["format"] == "NETCDF4_CLASSIC"
    assert rep2["format"] == "NETCDF4_CLASSIC"

    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    b3 = ncr.to_bytes(
        ds,
        encoding=enc,
        unlimited_dims=["time"],
        profile="archival_nc4_classic",
    )
    assert _sha256(b1) == _sha256(b2) == _sha256(b3)
    assert b1[8] == 2  # Superblock v2

    with ncr.open(p1) as reader:
        assert reader.file_format == "NETCDF4_CLASSIC"
        assert list(reader.variables) == ["lat", "lon", "tas"]
        got = np.asarray(reader.variables["tas"].read())
        np.testing.assert_allclose(got, arr, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Multi-thread vs single-thread Rayon invariance via subprocess.
    code = (
        "import hashlib, numpy as np, netcdfrust as ncr; "
        "arr = (np.arange(16*32*64, dtype=np.float32).reshape(16,32,64)*0.125)+273.15; "
        "ds = {'dims': {'t': 16, 'y': 32, 'x': 64}, 'vars': {'tas': (('t','y','x'), arr)}}; "
        "enc = {'tas': {'chunksizes': (8,16,32), 'zlib': True, 'complevel': 4, 'shuffle': True, 'fletcher32': True}}; "
        "b = ncr.to_bytes(ds, encoding=enc, unlimited_dims=['t'], profile='archival_nc4_classic'); "
        "print(hashlib.sha256(b).hexdigest())"
    )
    digests = []
    for threads in ("1", "4"):
        env = dict(os.environ)
        env["RAYON_NUM_THREADS"] = threads
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        digests.append(res.stdout.strip())
    assert digests[0] == digests[1]


def test_archival_nc4_classic_rejects_incompatible_options_and_preserves_atomic_target(
    tmp_path: pathlib.Path,
) -> None:
    ds = {
        "dims": {"x": 4},
        "vars": {"v": (("x",), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))},
    }
    target = tmp_path / "existing.nc"
    ncr.to_netcdf(ds, target, profile="archival_nc4_classic", atomic=True)
    baseline_sha = _sha256(target.read_bytes())

    # Unknown profile.
    with pytest.raises(ValueError, match="unsupported write profile"):
        ncr.to_netcdf(ds, target, profile="nonexistent_profile")

    # Incompatible explicit format.
    for bad_fmt in ("NETCDF4", "NETCDF3_CLASSIC", "CDF5"):
        with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
            ncr.to_netcdf(ds, target, format=bad_fmt, profile="archival_nc4_classic")

    # Append mode rejected.
    with pytest.raises(ValueError, match="mode='w'"):
        ncr.to_netcdf(ds, target, mode="a", profile="archival_nc4_classic")

    # Cloud-optimized / paged allocation rejected.
    with pytest.raises(ValueError, match="cloud_optimized"):
        ncr.to_netcdf(ds, target, cloud_optimized=True, profile="archival_nc4_classic")
    with pytest.raises(ValueError, match="cloud_optimized"):
        ncr.to_netcdf(ds, target, file_space_page_size=4096, profile="archival_nc4_classic")

    # Non-classic integer types rejected.
    for bad_dtype in (np.uint8, np.int64, np.uint64):
        bad_ds = {
            "dims": {"x": 4},
            "vars": {"v": (("x",), np.array([1, 2, 3, 4], dtype=bad_dtype))},
        }
        with pytest.raises((ValueError, TypeError)):
            ncr.to_netcdf(bad_ds, target, profile="archival_nc4_classic", atomic=True)

    # Explicit vlen string dtype rejected.
    str_ds = {
        "dims": {"x": 2},
        "vars": {"s": (("x",), np.array(["a", "b"], dtype=object))},
    }
    with pytest.raises(ValueError):
        ncr.to_netcdf(
            str_ds,
            target,
            encoding={"s": {"dtype": "str"}},
            profile="archival_nc4_classic",
            atomic=True,
        )

    # Non-standard compression filters rejected.
    for bad_comp in ("zstd", "lz4", "bzip2", "blosc"):
        with pytest.raises(ValueError):
            ncr.to_netcdf(
                ds,
                target,
                encoding={"v": {"chunksizes": (2,), "compression": bad_comp}},
                profile="archival_nc4_classic",
                atomic=True,
            )

    # Atomic failure must leave pre-existing file untouched and zero temp files behind.
    assert _sha256(target.read_bytes()) == baseline_sha
    assert [p.name for p in tmp_path.iterdir()] == ["existing.nc"]


def test_appender_add_dimension_and_ochk_chain_parity(tmp_path: pathlib.Path) -> None:
    """Regression for Issues #352 (OCHK continuation chain) and #353 (r+ createDimension)."""
    out_path = tmp_path / "append_dim_and_ochk.nc"
    with ncr.compat.Dataset(out_path, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("v", "f8", ("x",))
        v[:] = np.arange(4, dtype=np.float64)

    expected_attrs: dict[str, str] = {}
    with ncr.compat.Dataset(out_path, "r+") as ds:
        # #353: pure dimensions added in r+ mode (group fixed + root unlimited).
        ds.createDimension("u", None)
        g = ds.createGroup("grp")
        g.createDimension("k", 3)
        lv = g.createVariable("leaf", "f8", ("k",))
        lv[:] = np.array([1.0, 2.0, 3.0], dtype=np.float64)

        # #352: dense multi-OCHK attribute chain + grow an earlier attribute.
        v_var = ds.variables["v"]
        for i in range(24):
            name = f"oa_{i:02d}"
            val = "L" * 8192 if i == 0 else ("M" * 16384 if i == 12 else f"val-{i:02d}-{'z' * 64}")
            v_var.setncattr(name, val)
            expected_attrs[name] = val
        grown = "G" * 20480
        v_var.setncattr("oa_00", grown)
        expected_attrs["oa_00"] = grown

    with ncr.compat.Dataset(out_path, "r") as rs:
        assert list(rs.variables.keys()) == ["v"]
        assert list(rs.groups["grp"].variables.keys()) == ["leaf"]
        assert rs.groups["grp"].dimensions["k"].size == 3
        np.testing.assert_allclose(rs.groups["grp"].variables["leaf"][:], [1.0, 2.0, 3.0])
        for name, val in expected_attrs.items():
            assert rs.variables["v"].getncattr(name) == val

    netcdf4_mod: object | None = None
    try:
        import netCDF4

        netcdf4_mod = netCDF4
    except ImportError:
        netcdf4_mod = None
    if netcdf4_mod is not None:
        with netCDF4.Dataset(out_path, "r") as nc4:
            assert list(nc4.variables.keys()) == ["v"]
            assert list(nc4.groups["grp"].variables.keys()) == ["leaf"]
            assert nc4.groups["grp"].dimensions["k"].size == 3
            np.testing.assert_allclose(nc4.groups["grp"].variables["leaf"][:], [1.0, 2.0, 3.0])
            for name, val in expected_attrs.items():
                assert nc4.variables["v"].getncattr(name) == val

    for tool in ("h5stat", "h5repack"):
        exe = shutil.which(tool)
        if exe is None:
            continue
        cmd = (
            [exe, str(out_path), str(tmp_path / "repacked_353.nc")]
            if tool == "h5repack"
            else [exe, str(out_path)]
        )
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "HDF5-DIAG" not in res.stderr
