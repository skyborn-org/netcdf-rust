"""Tests for slicing validation, stream type checks, VLen dtypes, and string hyperslabs."""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pytest

import netcdfrust

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "testdata"


def _fixture(subdir: str, name: str) -> pathlib.Path:
    path = TESTDATA_DIR / subdir / name
    if not path.exists():
        pytest.skip(f"fixture {subdir}/{name} not found")
    return path


def test_bool_index_rejected() -> None:
    from netcdfrust.dataset import normalize_basic_key

    with pytest.raises(IndexError):
        normalize_basic_key(True, (3,))
    with pytest.raises(IndexError):
        normalize_basic_key(np.bool_(False), (3,))


def test_text_stream_rejected() -> None:
    with pytest.raises(TypeError, match="binary"):
        netcdfrust.open(io.StringIO("not netcdf"))


def test_vlen_and_string_hyperslab() -> None:
    path = _fixture("netcdf4", "nc4_descendant_unlimited.nc")
    with netcdfrust.open(path) as ds:
        labels = ds["labels"]
        full = labels[:]
        np.testing.assert_array_equal(labels[1:3], full[1:3])
        assert labels[::-1].shape == full[::-1].shape
        seqs = ds["sequences"]
        assert seqs.dtype == np.dtype("object")
        np.testing.assert_array_equal(seqs[0][()], np.array([7, 8], dtype=np.int32))
        assert seqs[1:3].shape == (2,)
