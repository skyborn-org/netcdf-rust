"""Tests for typed Python exceptions, backend_info/capabilities, Arrow C Data Interface, and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import netcdfrust as ncr


def _write_sample_nc(path: Path) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = "Ecosystem test fixture"
        ds.createDimension("time", 4)
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 4)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2020-01-01"
        t.calendar = "standard"
        t[:] = np.arange(4, dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.array([-10.0, 0.0, 10.0], dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float32)

        temp = ds.createVariable("temp", "f4", ("time", "lat", "lon"), fill_value=np.float32(-999.0))
        temp.units = "K"
        temp.standard_name = "air_temperature"
        data = np.arange(48, dtype=np.float32).reshape(4, 3, 4) + 270.0
        data[0, 1, 2] = -999.0
        temp[:] = data


def test_typed_exception_hierarchy(tmp_path: Path) -> None:
    assert issubclass(ncr.UnsupportedFilterError, ncr.NetcdfError)
    assert issubclass(ncr.UnsupportedEncodingError, ncr.NetcdfError)
    assert issubclass(ncr.ChecksumError, ncr.NetcdfError)
    assert issubclass(ncr.ResourceLimitError, ncr.NetcdfError)
    assert issubclass(ncr.SliceOutOfBoundsError, IndexError)
    assert issubclass(ncr.DatasetNotFoundError, KeyError)
    assert issubclass(ncr.GroupNotFoundError, KeyError)
    assert issubclass(ncr.AttributeNotFoundError, KeyError)

    missing = tmp_path / "does_not_exist.nc"
    with pytest.raises(FileNotFoundError):
        ncr.NcFileHandle.open(str(missing))

    sample = tmp_path / "sample.nc"
    _write_sample_nc(sample)
    handle = ncr.NcFileHandle.open(str(sample))
    with pytest.raises(ncr.DatasetNotFoundError):
        handle.read_variable("missing_var")
    with pytest.raises(ncr.GroupNotFoundError):
        handle.group_metadata("missing_group")


def _hdf5_jenkins_lookup3(data: bytes) -> int:
    """Compute HDF5's Jenkins lookup3 metadata checksum."""
    import struct

    def _rot(x: int, k: int) -> int:
        return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF

    length = len(data)
    a = b = c = (0xDEADBEEF + length) & 0xFFFFFFFF
    i = 0
    while length - i > 12:
        a = (a + struct.unpack_from("<I", data, i)[0]) & 0xFFFFFFFF
        b = (b + struct.unpack_from("<I", data, i + 4)[0]) & 0xFFFFFFFF
        c = (c + struct.unpack_from("<I", data, i + 8)[0]) & 0xFFFFFFFF
        a = (a - c) & 0xFFFFFFFF
        a ^= _rot(c, 4)
        c = (c + b) & 0xFFFFFFFF
        b = (b - a) & 0xFFFFFFFF
        b ^= _rot(a, 6)
        a = (a + c) & 0xFFFFFFFF
        c = (c - b) & 0xFFFFFFFF
        c ^= _rot(b, 8)
        b = (b + a) & 0xFFFFFFFF
        a = (a - c) & 0xFFFFFFFF
        a ^= _rot(c, 16)
        c = (c + b) & 0xFFFFFFFF
        b = (b - a) & 0xFFFFFFFF
        b ^= _rot(a, 19)
        a = (a + c) & 0xFFFFFFFF
        c = (c - b) & 0xFFFFFFFF
        c ^= _rot(b, 4)
        b = (b + a) & 0xFFFFFFFF
        i += 12
    rem = data[i:]
    if rem:
        padded = rem + b"\x00" * (12 - len(rem))
        a = (a + struct.unpack_from("<I", padded, 0)[0]) & 0xFFFFFFFF
        b = (b + struct.unpack_from("<I", padded, 4)[0]) & 0xFFFFFFFF
        c = (c + struct.unpack_from("<I", padded, 8)[0]) & 0xFFFFFFFF
        c ^= b
        c = (c - _rot(b, 14)) & 0xFFFFFFFF
        a ^= c
        a = (a - _rot(c, 11)) & 0xFFFFFFFF
        b ^= a
        b = (b - _rot(a, 25)) & 0xFFFFFFFF
        c ^= b
        c = (c - _rot(b, 16)) & 0xFFFFFFFF
        a ^= c
        a = (a - _rot(c, 4)) & 0xFFFFFFFF
        b ^= a
        b = (b - _rot(a, 14)) & 0xFFFFFFFF
        c ^= b
        c = (c - _rot(b, 24)) & 0xFFFFFFFF
    return c


def test_exception_recovery_hints(tmp_path: Path) -> None:
    import struct
    import xarray as xr
    from netcdfrust.compat import h5py as ncr_h5py

    # 1. Corrupt signature / invalid magic -> ValueError with scan_file & recover_file hints.
    bad_magic = tmp_path / "corrupt_magic.nc"
    bad_magic.write_bytes(b"NOT_A_VALID_NETCDF_OR_HDF5_FILE_HEADER")
    with pytest.raises(ValueError) as magic_exc:
        ncr.NcFileHandle.open(str(bad_magic))
    magic_msg = str(magic_exc.value)
    assert "scan_file" in magic_msg
    assert "recover_file" in magic_msg

    # 2. HDF5 fletcher32 checksum mismatch -> ChecksumError with scan_file & recover_file hints.
    f32_path = tmp_path / "fletcher32_corrupt.h5"
    with ncr_h5py.File(str(f32_path), "w") as f:
        f.create_dataset(
            "vals",
            data=np.arange(16, dtype=np.float32),
            chunks=(16,),
            fletcher32=True,
        )
    raw = bytearray(f32_path.read_bytes())
    h_f32 = ncr.NcFileHandle.open(str(f32_path))
    manifest = h_f32.chunk_manifest("vals")
    chunk_offset = int(manifest["first_offset"])
    raw[chunk_offset] ^= 0xFF
    with pytest.raises(ncr.ChecksumError) as cksum_exc:
        ncr.NcFileHandle.from_bytes(bytes(raw)).read_variable("vals")
    cksum_msg = str(cksum_exc.value)
    assert "scan_file" in cksum_msg
    assert "recover_file" in cksum_msg
    assert "checksum mismatch" in cksum_msg

    # 2b. Corrupt HDF5 B-tree signature -> ValueError with scan_file & recover_file hints.
    btree_corrupt = bytearray(f32_path.read_bytes())
    first_tree = btree_corrupt.find(b"TREE")
    assert first_tree != -1
    btree_corrupt[first_tree : first_tree + 4] = b"XXXX"
    with pytest.raises(ValueError) as sig_exc:
        ncr.NcFileHandle.from_bytes(bytes(btree_corrupt)).read_variable("vals")
    sig_msg = str(sig_exc.value)
    assert "scan_file" in sig_msg
    assert "recover_file" in sig_msg
    assert "B-tree signature" in sig_msg

    # 3. Unsupported filters (scaleoffset float E-scale & unknown filter ID) ->
    #    UnsupportedFilterError with supported_filters & FilterRegistry guidance and no C source path.
    so_path = tmp_path / "scaleoffset_float.nc"
    ds = xr.Dataset({"so_vals": ("x", np.linspace(0.0, 10.0, 16, dtype=np.float32))})
    ncr.to_netcdf(
        ds,
        str(so_path),
        encoding={"so_vals": {"compression": "scaleoffset", "complevel": 2, "chunksizes": (16,)}},
    )
    so_base = so_path.read_bytes()
    cd = struct.pack("<IIIII", 0, 2, 16, 1, 4)
    pos = so_base.find(cd)
    assert pos != -1, "expected scaleoffset filter client_data in written HDF5 file"
    ohdr = so_base.rfind(b"OHDR", 0, pos)
    assert ohdr != -1
    flags = so_base[ohdr + 5]
    sz_len = 1 << (flags & 0x03)
    cur = ohdr + 6
    if flags & 0x20:
        cur += 16
    if flags & 0x10:
        cur += 4
    chunk0_sz = int.from_bytes(so_base[cur : cur + sz_len], "little")
    cksum_pos = cur + sz_len + chunk0_sz
    assert struct.unpack_from("<I", so_base, cksum_pos)[0] == _hdf5_jenkins_lookup3(so_base[ohdr:cksum_pos])

    escale_raw = bytearray(so_base)
    struct.pack_into("<I", escale_raw, pos, 1)  # SCALE_FLOAT_ESCALE
    struct.pack_into("<I", escale_raw, cksum_pos, _hdf5_jenkins_lookup3(bytes(escale_raw[ohdr:cksum_pos])))
    with pytest.raises(ncr.UnsupportedFilterError) as escale_exc:
        ncr.NcFileHandle.from_bytes(bytes(escale_raw)).read_variable("so_vals")
    escale_msg = str(escale_exc.value)
    assert "supported_filters" in escale_msg
    assert "FilterRegistry" in escale_msg
    assert "H5Zscaleoffset.c" not in escale_msg
    assert "scaleoffset float E-scale" in escale_msg

    unknown_raw = bytearray(so_base)
    assert struct.unpack_from("<H", unknown_raw, pos - 6)[0] == 6
    struct.pack_into("<H", unknown_raw, pos - 6, 65000)
    struct.pack_into("<I", unknown_raw, cksum_pos, _hdf5_jenkins_lookup3(bytes(unknown_raw[ohdr:cksum_pos])))
    with pytest.raises(ncr.UnsupportedFilterError) as unknown_exc:
        ncr.NcFileHandle.from_bytes(bytes(unknown_raw)).read_variable("so_vals")
    unknown_msg = str(unknown_exc.value)
    assert "supported_filters" in unknown_msg
    assert "FilterRegistry" in unknown_msg
    assert "65000" in unknown_msg

    # 4. ResourceLimitError -> includes measured/limit values and SecurityLimits guidance.
    with pytest.raises(ncr.ResourceLimitError) as lim_exc:
        ncr.NcFileHandle.open(
            str(f32_path),
            security=ncr.SecurityLimits(max_chunk_bytes=16),
        ).read_variable("vals")
    lim_msg = str(lim_exc.value)
    assert "SecurityLimits" in lim_msg
    assert "16" in lim_msg


def test_backend_info_and_capabilities() -> None:
    info = ncr.backend_info()
    assert info["name"] == "netcdf-rust"
    assert info["arrow_c_data_interface"] is True
    assert info["gil_free"] is True
    assert "NETCDF4" in info["supported_formats"]
    assert "CDF5" in info["supported_formats"]
    assert isinstance(info["filters"], list) and len(info["filters"]) >= 3

    caps = ncr.capabilities()
    for key in (
        "read_classic",
        "read_cdf5",
        "read_netcdf4",
        "arrow_c_data_interface",
        "chunk_manifest_classic",
        "chunk_manifest_hdf5",
        "multi_file_datatree",
        "dask_hlg_layer",
        "dataframe_bridge",
    ):
        assert caps[key] is True


def test_arrow_c_data_interface_variable_export(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")

    sample = tmp_path / "sample.nc"
    _write_sample_nc(sample)
    before = ncr.arrow_live_buffer_count()

    handle = ncr.NcFileHandle.open(str(sample))
    holder = handle.variable_to_arrow("temp", mask_fill=True, scale_values=False)
    assert holder.num_rows == 48
    assert holder.null_count == 1

    arr = pa.array(holder)
    assert arr.null_count == 1
    assert arr[0].as_py() == pytest.approx(270.0)
    assert arr[6].as_py() is None
    assert arr[-1].as_py() == pytest.approx(317.0)

    del arr, holder
    assert ncr.arrow_live_buffer_count() == before


def test_cli_json_stats_validate_copy_and_errors(tmp_path: Path) -> None:
    sample = tmp_path / "sample.nc"
    _write_sample_nc(sample)

    info_out = tmp_path / "info.json"
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "info",
            str(sample),
            "--values",
            "--json",
            "-o",
            str(info_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    payload = json.loads(info_out.read_text(encoding="utf-8"))
    assert payload["format"] == "NETCDF4"
    assert payload["variables"]["temp"]["stats"]["fill_count"] == 1
    assert payload["variables"]["temp"]["stats"]["finite_count"] == 47

    stats_res = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "stats", str(sample), "-v", "temp", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    st = json.loads(stats_res.stdout)
    assert st["temp"]["min"] == pytest.approx(270.0)
    assert st["temp"]["max"] == pytest.approx(317.0)

    val_res = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "validate", str(sample), "--json"],
        capture_output=True,
        text=True,
    )
    val_payload = json.loads(val_res.stdout)
    assert val_payload["integrity"]["exit_code"] == 0

    copied = tmp_path / "copied.nc"
    copy_res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "copy",
            str(sample),
            "-o",
            str(copied),
            "-k",
            "netcdf4",
            "-d",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert copied.exists()
    assert copy_res.returncode == 0

    cmp_res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "compare",
            str(sample),
            str(copied),
            "--ignore-attr",
            "history",
            "--atol",
            "0.0",
            "--rtol",
            "0.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cmp_res.stdout)["identical"] is True

    err_res = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "info", str(tmp_path / "nope.nc"), "--json"],
        capture_output=True,
        text=True,
    )
    assert err_res.returncode == 1
    err_payload = json.loads(err_res.stderr)
    assert err_payload["error"]["type"] == "FileNotFoundError"

    # Verify CLI --version and package import avoid heavy eager imports.
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, netcdfrust; "
                "assert not ({'numpy','xarray','dask','pyarrow','polars','duckdb'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert probe.returncode == 0


def test_cli_broken_pipe_exits_zero(tmp_path: Path) -> None:
    sample = tmp_path / "sample.nc"
    _write_sample_nc(sample)
    code = (
        "import io, sys\n"
        "from unittest.mock import patch\n"
        "from netcdfrust import cli\n"
        "f = io.StringIO()\n"
        "def boom(_):\n"
        "    raise BrokenPipeError()\n"
        "f.write = boom\n"
        "with patch.object(sys, 'stdout', f):\n"
        f"    raise SystemExit(cli.main(['dump', {str(sample)!r}]))\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert res.returncode == 0

    # #311-7: catalog subcommand also exits 0 on BrokenPipeError without stderr noise.
    db_path = tmp_path / "cat_pipe.sqlite"
    cat_code = (
        "import io, sys\n"
        "from unittest.mock import patch\n"
        "from netcdfrust import NetcdfCatalog, cli\n"
        f"with NetcdfCatalog({str(db_path)!r}) as cat:\n"
        f"    cat.build([{str(sample)!r}])\n"
        "f = io.StringIO()\n"
        "def boom(_):\n"
        "    raise BrokenPipeError()\n"
        "f.write = boom\n"
        "with patch.object(sys, 'stdout', f):\n"
        f"    raise SystemExit(cli.main(['catalog', 'query', {str(db_path)!r}]))\n"
    )
    cat_res = subprocess.run([sys.executable, "-B", "-c", cat_code], capture_output=True, text=True)
    assert cat_res.returncode == 0
    assert cat_res.stderr == ""
