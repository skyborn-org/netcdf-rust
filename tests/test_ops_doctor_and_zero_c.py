"""Tests for repack_netcdf, compare_netcdf, validate_netcdf, doctor, and zero-C interop."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import compat
from netcdfrust.diagnostics import _probe_zero_c_linkage, _read_pe_import_dlls


def _make_sample_classic(path: Path) -> None:
    import xarray as xr

    temps = np.arange(12, dtype=np.float32).reshape(3, 4) + 270.0
    ds = xr.Dataset(
        {
            "ta": (
                ("time", "x"),
                temps,
                {"units": "K", "standard_name": "air_temperature"},
            )
        },
        coords={
            "time": (
                "time",
                np.array([0.0, 1.0, 2.0], dtype=np.float64),
                {"units": "days since 2024-01-01", "calendar": "standard"},
            )
        },
        attrs={"Conventions": "CF-1.8", "title": "zero-c sample"},
    )
    ncr.to_netcdf(ds, path, format="CLASSIC")


def test_import_and_doctor_avoid_heavy_optional_imports() -> None:
    code = (
        "import json, sys, netcdfrust; "
        "from netcdfrust.diagnostics import format_doctor_report; "
        "assert 'numpy' not in sys.modules, 'numpy imported eagerly'; "
        "assert 'xarray' not in sys.modules, 'xarray imported eagerly'; "
        "rep = netcdfrust.doctor(); "
        "assert 'netcdf-rust' in format_doctor_report(rep); "
        "assert 'numpy' not in sys.modules, 'doctor imported numpy'; "
        "assert 'xarray' not in sys.modules, 'doctor imported xarray'; "
        "assert rep['name'] == 'netcdf-rust'; "
        "assert rep['system']['topology']['logical_cpus'] >= 1; "
        "print(json.dumps(rep))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "zero_c_linkage" in payload
    assert "resource_budget" in payload
    assert "xarray_backend" in payload
    assert isinstance(payload["filters"], list)


def test_doctor_reports_active_resource_budget_and_cli_json() -> None:
    with ncr.resource_budget(max_mem="64MiB", num_threads=2, auto_stream="always"):
        rep = ncr.doctor()
    rb = rep["resource_budget"]
    assert rb["active_budget"]["max_mem"] == 64 * 1024 * 1024
    assert rb["active_budget"]["num_threads"] == 2
    assert rb["active_budget"]["auto_stream"] == "always"
    assert rb["active_num_threads"] == 2

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["version"] == rep["version"]
    assert "zero_c_linkage" in cli_rep


def test_repack_compare_validate_and_zero_c_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src_classic.nc"
    dst = tmp_path / "dst_nc4.nc"
    dry = tmp_path / "dry_nc4.nc"
    _make_sample_classic(src)

    val_ok = ncr.validate_netcdf(src, check_standard_names=False)
    assert val_ok["integrity"]["exit_code"] == 0
    assert "cf" in val_ok
    assert val_ok["exit_code"] in (0, 1)

    dry_rep = ncr.repack_netcdf(
        src,
        dry,
        format="nc4",
        default_chunks=[2, 4],
        deflate_level=4,
        shuffle=True,
        dry_run=True,
    )
    assert dry_rep["dry_run"] is True
    assert not dry.exists()

    rep = ncr.repack_netcdf(
        src,
        dst,
        format="nc4",
        default_chunks=[2, 4],
        deflate_level=4,
        shuffle=True,
    )
    assert rep["engine"] == "convert_netcdf_kind"
    assert dst.is_file()
    assert rep["input_bytes"] > 0
    assert rep["output_bytes"] > 0
    assert rep["compression_ratio"] is not None

    diff = ncr.compare_netcdf(str(src), str(dst), compare_format=False, compare_chunking=False)
    assert diff.exit_code == 0

    rechunked = tmp_path / "rechunked.nc"
    rch_rep = ncr.repack_netcdf(
        dst,
        rechunked,
        default_chunks=[3, 2],
        max_mem_bytes=4 * 1024 * 1024,
        temp_dir=tmp_path,
    )
    assert rch_rep["engine"] == "rechunk_netcdf"
    assert rechunked.is_file()
    assert (
        ncr.compare_netcdf(str(dst), str(rechunked), compare_format=False, compare_chunking=False).exit_code
        == 0
    )

    corrupt = tmp_path / "corrupt.nc"
    corrupt.write_bytes(b"CDF\x01\x00\x00\x00")
    val_bad = ncr.validate_netcdf(corrupt, check_standard_names=False)
    assert val_bad["valid"] is False
    assert val_bad["exit_code"] == 1

    # Verify CLI repack roundtrip produces a valid file without C libraries.
    cli_out = tmp_path / "cli_out.nc"
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "repack",
            str(src),
            "-o",
            str(cli_out),
            "-k",
            "nc4",
            "-d",
            "2",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(cli_proc.stdout)
    assert cli_rep["output_bytes"] > 0
    assert cli_out.is_file()
    with ncr.open_dataset(cli_out) as ds:
        assert ds["ta"].shape == (3, 4)
        np.testing.assert_allclose(ds["ta"].values, np.arange(12, dtype=np.float32).reshape(3, 4) + 270.0)


def test_repack_rejects_missing_input(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, OSError)):
        ncr.repack_netcdf(tmp_path / "missing.nc", tmp_path / "out.nc", format="nc4")


def _build_synthetic_pe(dll_names: list[str], *, pe32_plus: bool, empty_imports: bool = False) -> bytes:
    """Build a minimal valid PE32 or PE32+ image with an .idata import section."""
    e_lfanew = 0x80
    opt_size = 240 if pe32_plus else 224
    magic = 0x20B if pe32_plus else 0x10B
    data_dir_rel = 112 if pe32_plus else 96

    sec_rva = 0x2000
    sec_raw_ptr = 0x200

    # Build .idata section bytes: descriptors followed by NUL-terminated DLL names.
    if empty_imports:
        import_rva = 0
        import_size = 0
        idata = b"\x00" * 64
    else:
        desc_table_size = (len(dll_names) + 1) * 20
        name_cursor = desc_table_size
        descriptors = bytearray()
        names_blob = bytearray()
        for dll in dll_names:
            raw_name = dll.encode("latin-1") + b"\x00"
            descriptors.extend(struct.pack("<IIIII", 0, 0, 0, sec_rva + name_cursor, 0))
            names_blob.extend(raw_name)
            name_cursor += len(raw_name)
        descriptors.extend(b"\x00" * 20)
        idata = bytes(descriptors + names_blob)
        import_rva = sec_rva
        import_size = len(descriptors)

    sec_raw_size = max(len(idata), 0x200)
    idata_padded = idata.ljust(sec_raw_size, b"\x00")

    image = bytearray(sec_raw_ptr + sec_raw_size)
    image[0:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, e_lfanew)
    image[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"

    coff_off = e_lfanew + 4
    struct.pack_into(
        "<HHIIIHH", image, coff_off, 0x8664 if pe32_plus else 0x14C, 1, 0, 0, 0, opt_size, 0x2000
    )

    opt_off = coff_off + 20
    struct.pack_into("<H", image, opt_off, magic)
    struct.pack_into("<I", image, opt_off + data_dir_rel - 4, 16)
    struct.pack_into("<II", image, opt_off + data_dir_rel + 8, import_rva, import_size)

    sec_off = opt_off + opt_size
    image[sec_off : sec_off + 8] = b".idata\x00\x00"
    struct.pack_into("<IIII", image, sec_off + 8, len(idata), sec_rva, sec_raw_size, sec_raw_ptr)

    image[sec_raw_ptr : sec_raw_ptr + sec_raw_size] = idata_padded
    return bytes(image)


@pytest.mark.parametrize("pe32_plus", [False, True])
def test_windows_pe_zero_c_linkage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pe32_plus: bool) -> None:
    monkeypatch.setattr("netcdfrust.diagnostics.platform.system", lambda: "Windows")

    clean_pe = tmp_path / "clean.pyd"
    clean_pe.write_bytes(
        _build_synthetic_pe(
            ["KERNEL32.dll", "VCRUNTIME140.dll", r"C:\netcdf\bin\python312.dll"],
            pe32_plus=pe32_plus,
        )
    )
    res_clean = _probe_zero_c_linkage(str(clean_pe))
    assert res_clean == {
        "extension_path": str(clean_pe),
        "tool": "pe_imports",
        "checked": True,
        "clean": True,
        "linked_c_libs": [],
    }

    dirty_pe = tmp_path / "dirty.pyd"
    dirty_pe.write_bytes(
        _build_synthetic_pe(
            ["KERNEL32.dll", "netcdf.dll", "hdf5.dll", "hdf5_hl.dll", "libnetcdf.dll", "libhdf5.dll"],
            pe32_plus=pe32_plus,
        )
    )
    res_dirty = _probe_zero_c_linkage(str(dirty_pe))
    assert res_dirty["tool"] == "pe_imports"
    assert res_dirty["checked"] is True
    assert res_dirty["clean"] is False
    assert res_dirty["linked_c_libs"] == [
        "netcdf.dll",
        "hdf5.dll",
        "hdf5_hl.dll",
        "libnetcdf.dll",
        "libhdf5.dll",
    ]

    empty_pe = tmp_path / "empty_imports.pyd"
    empty_pe.write_bytes(_build_synthetic_pe([], pe32_plus=pe32_plus, empty_imports=True))
    res_empty = _probe_zero_c_linkage(str(empty_pe))
    assert res_empty["tool"] == "pe_imports"
    assert res_empty["checked"] is True
    assert res_empty["clean"] is True
    assert res_empty["linked_c_libs"] == []

    # Truncated / malformed PE images must report checked=False, clean=None.
    raw_valid = clean_pe.read_bytes()
    trunc_pe = tmp_path / "truncated.pyd"
    trunc_pe.write_bytes(raw_valid[: 0x200 + 10])
    assert _read_pe_import_dlls(str(trunc_pe)) is None
    res_trunc = _probe_zero_c_linkage(str(trunc_pe))
    assert res_trunc == {
        "extension_path": str(trunc_pe),
        "tool": "pe_imports",
        "checked": False,
        "clean": None,
        "linked_c_libs": [],
    }

    bad_pe = tmp_path / "not_a_pe.pyd"
    bad_pe.write_bytes(b"\x7fELF" + b"\x00" * 128)
    res_bad = _probe_zero_c_linkage(str(bad_pe))
    assert res_bad == {
        "extension_path": str(bad_pe),
        "tool": "pe_imports",
        "checked": False,
        "clean": None,
        "linked_c_libs": [],
    }


def test_compat_dataset_mkdir_parents_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import xarray as xr

    missing_target = tmp_path / "missing_dir" / "a.nc"
    for mode in ("w", "x", "a"):
        with pytest.raises(FileNotFoundError):
            compat.Dataset(missing_target, mode)

    # Opt-in mkdir_parents=True creates missing parent directories on write/sync.
    with compat.Dataset(missing_target, "w", mkdir_parents=True) as ds:
        ds.createDimension("x", 2)
        v = ds.createVariable("val", "f4", ("x",))
        v[:] = np.array([1.0, 2.0], dtype=np.float32)
    assert missing_target.is_file()

    # sync() and close() also verify parent directory when mkdir_parents=False
    # on deferred-write datasets (Classic / diskless+persist).
    ephemeral_dir = tmp_path / "ephemeral"
    ephemeral_dir.mkdir()
    ephemeral_file = ephemeral_dir / "s.nc"
    ds_sync = compat.Dataset(ephemeral_file, "w", format="NETCDF3_CLASSIC")
    try:
        ds_sync.createDimension("x", 1)
        ephemeral_dir.rmdir()
        with pytest.raises(FileNotFoundError):
            ds_sync.sync()
        with pytest.raises(FileNotFoundError):
            ds_sync.close()
        assert not ephemeral_dir.exists()
    finally:
        ephemeral_dir.mkdir(exist_ok=True)
        ds_sync.close()

    # diskless=True, persist=False does not require parent directory existence.
    mem_target = tmp_path / "missing_diskless_dir" / "mem.nc"
    with compat.Dataset(mem_target, "w", diskless=True) as ds_mem:
        ds_mem.createDimension("x", 2)
        v_mem = ds_mem.createVariable("val", "f4", ("x",))
        v_mem[:] = np.array([3.0, 4.0], dtype=np.float32)
        ds_mem.sync()
    assert not mem_target.parent.exists()

    # diskless=True, persist=True enforces mkdir_parents consistently across __init__/sync/close.
    persist_target = tmp_path / "missing_persist_dir" / "persist.nc"
    with pytest.raises(FileNotFoundError):
        compat.Dataset(persist_target, "w", diskless=True, persist=True)
    with compat.Dataset(persist_target, "w", diskless=True, persist=True, mkdir_parents=True) as ds_persist:
        ds_persist.createDimension("x", 2)
        v_persist = ds_persist.createVariable("val", "f4", ("x",))
        v_persist[:] = np.array([7.0, 8.0], dtype=np.float32)
    assert persist_target.is_file()

    # Relative filename in existing cwd works without mkdir_parents=True.
    monkeypatch.chdir(tmp_path)
    with compat.Dataset("out.nc", "w") as ds_rel:
        ds_rel.createDimension("x", 2)
        v_rel = ds_rel.createVariable("val", "f4", ("x",))
        v_rel[:] = np.array([5.0, 6.0], dtype=np.float32)
    assert (tmp_path / "out.nc").is_file()

    # High-level to_netcdf still auto-creates parent directories.
    auto_target = tmp_path / "auto_parent" / "sub" / "out.nc"
    xr_ds = xr.Dataset({"val": (("x",), np.array([1.0, 2.0], dtype=np.float32))})
    ncr.to_netcdf(xr_ds, auto_target, format="NETCDF4")
    assert auto_target.is_file()
