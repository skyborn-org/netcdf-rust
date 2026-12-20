"""Tests for filesystem-aware storage selection, snapshot drift, and HPC I/O options."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

import netcdfrust
from netcdfrust._netcdfrust_rs import NcFileHandle

_FIXTURE_NC4 = Path(__file__).resolve().parent.parent / "testdata" / "netcdf4" / "nc4_basic.nc"
_FIXTURE_CLASSIC = (
    Path(__file__).resolve().parent.parent / "testdata" / "pnetcdf" / "pnetcdf_cdf1_fixed.nc"
)


@pytest.mark.parametrize("fixture", [_FIXTURE_NC4, _FIXTURE_CLASSIC])
def test_default_open_uses_lockless_positional_storage_and_exposes_diagnostics(fixture: Path) -> None:
    if not fixture.exists():
        pytest.skip(f"missing fixture {fixture.name}")
    with netcdfrust.open(fixture, storage_mode="auto") as ds:
        assert ds.storage_mode == "auto"
        assert ds.resolved_storage_mode == "file"
        assert ds.file_locking == "none"
        assert ds.filesystem_kind in {"local", "network", "fuse", "unknown"}


def test_storage_mode_locking_and_consistency_validation() -> None:
    if not _FIXTURE_NC4.exists():
        pytest.skip("missing fixture nc4_basic.nc")
    with pytest.raises(ValueError, match="storage mode"):
        NcFileHandle.open(str(_FIXTURE_NC4), storage_mode="invalid")
    with pytest.raises(ValueError, match="locking mode"):
        NcFileHandle.open(str(_FIXTURE_NC4), file_locking="invalid")
    with pytest.raises(ValueError, match="consistency policy"):
        NcFileHandle.open(str(_FIXTURE_NC4), consistency_policy="invalid")


def test_strict_snapshot_detects_external_modification_and_truncation(tmp_path: Path) -> None:
    if not _FIXTURE_CLASSIC.exists():
        pytest.skip("missing fixture pnetcdf_cdf1_fixed.nc")
    target = tmp_path / "copy.nc"
    shutil.copy2(_FIXTURE_CLASSIC, target)

    with netcdfrust.open(
        target,
        storage_mode="file",
        strict_snapshot=True,
        file_locking="none",
        consistency_policy="error",
        io_max_retries=2,
        retry_estale=True,
    ) as ds:
        var_name = next(iter(ds.variables))
        before = np.asarray(ds[var_name][:])
        assert before.size > 0

        # Touch mtime externally while keeping contents readable.
        now = time.time() + 5.0
        os.utime(target, (now, now))
        with pytest.raises(OSError, match="modified externally"):
            _ = ds[var_name][:]

    # Default (non-strict) mode detects truncation on short read.
    shutil.copy2(_FIXTURE_CLASSIC, target)
    with netcdfrust.open(target, storage_mode="file") as ds:
        var_name = next(iter(ds.variables))
        with target.open("r+b") as fh:
            fh.truncate(16)
        with pytest.raises(OSError, match="modified externally"):
            _ = ds[var_name][:]
