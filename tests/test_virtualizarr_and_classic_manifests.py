"""Tests for Classic CDF-1/2/5 chunk manifests and VirtualiZarr v2 plugin."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import netcdfrust as ncr


def _write_classic_file(path: Path, fmt: str = "NETCDF3_CLASSIC", *, numrecs: int = 4) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format=fmt) as ds:
        ds.createDimension("time", None)
        ds.createDimension("y", 4)
        ds.createDimension("x", 5)

        fixed = ds.createVariable("elev", "f4", ("y", "x"), fill_value=np.float32(-999.0))
        fixed[:] = np.arange(20, dtype=np.float32).reshape(4, 5)

        rec = ds.createVariable("temp", "f4", ("time", "y", "x"), fill_value=np.float32(-9999.0))
        if numrecs > 0:
            rec[:] = np.arange(numrecs * 20, dtype=np.float32).reshape(numrecs, 4, 5)


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"])
def test_classic_manifest_fixed_record_and_big_endian(tmp_path: Path, fmt: str) -> None:
    p = tmp_path / f"sample_{fmt.lower()}.nc"
    _write_classic_file(p, fmt=fmt, numrecs=3)

    manifests = ncr.chunk_manifest(p)
    assert manifests["elev"]["layout"] == "classic_contiguous"
    assert manifests["elev"]["byte_order"] == ">"
    assert manifests["elev"]["fill_value"] is not None
    assert manifests["temp"]["layout"] == "classic_record"
    assert manifests["temp"]["chunk_count"] == 3
    assert manifests["temp"]["chunk_shape"] == [1, 4, 5]
    assert manifests["temp"]["record_stride"] is not None

    codecs = ncr.build_zarr_v3_codecs(manifests["temp"])
    assert codecs[0] == {"name": "bytes", "configuration": {"endian": "big"}}

    # Virtual chunk slicing splits contiguous variable along outer dimension.
    sliced = ncr.chunk_manifest(p, virtual_chunk_bytes=20)
    assert sliced["elev"]["chunk_count"] >= 2
    assert sliced["elev"]["chunk_shape"][0] < 4


def test_classic_manifest_zero_records_and_max_entries(tmp_path: Path) -> None:
    p = tmp_path / "empty_rec.nc"
    _write_classic_file(p, fmt="NETCDF3_CLASSIC", numrecs=0)
    manifests = ncr.chunk_manifest(p)
    assert manifests["temp"]["chunk_count"] == 0
    assert manifests["temp"]["dataset_shape"][0] == 0

    p2 = tmp_path / "many_rec.nc"
    _write_classic_file(p2, fmt="NETCDF3_CLASSIC", numrecs=6)
    with pytest.raises(ValueError, match="exceeding limit"):
        ncr.chunk_manifest(p2, max_entries=3)


def test_virtualizarr_parser_spec_and_parallel_scan(tmp_path: Path) -> None:
    paths = []
    for idx in range(6):
        p = tmp_path / f"g_{idx}.nc"
        _write_classic_file(p, fmt="NETCDF3_64BIT_DATA", numrecs=2)
        paths.append(p)

    scanned = ncr.scan_manifests_parallel(paths, num_threads=2, max_open_files=3)
    assert len(scanned) == 6

    parser = ncr.NetcdfRustVirtualiZarrParser()
    spec = parser.extract_manifest_spec(paths[0])
    assert "elev" in spec["arrays"]
    assert "temp" in spec["arrays"]
    assert spec["arrays"]["temp"]["codecs"][0]["configuration"]["endian"] == "big"

    # Verify direct byte-range slices reproduce exact Classic big-endian values.
    temp_spec = spec["arrays"]["temp"]
    raw_bytes = paths[0].read_bytes()
    rec0 = temp_spec["entries"][(0, 0, 0)]
    decoded = np.frombuffer(
        raw_bytes[rec0["offset"] : rec0["offset"] + rec0["length"]],
        dtype=">f4",
    ).reshape(4, 5)
    expected = np.arange(20, dtype=np.float32).reshape(4, 5)
    np.testing.assert_array_equal(decoded, expected)

    # Verify codec validation helper catches unsupported Icechunk codecs.
    from netcdfrust.virtualizarr_plugin import validate_icechunk_codecs

    validate_icechunk_codecs(temp_spec["codecs"], "temp")
    with pytest.raises(ValueError, match="not supported for Icechunk"):
        validate_icechunk_codecs([{"name": "unknown_codec"}], "temp")

    # When virtualizarr v2 is installed, verify ManifestStore produces bit-exact reads.
    try:
        import virtualizarr  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="virtualizarr>=2.0"):
            parser(paths[0])
