"""Tests for strict fail-fast API contracts in netcdfrust compat layers."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

import netcdfrust
from netcdfrust import compat as compat_mod
from netcdfrust import compat_h5py


def test_num2date_missing_cftime_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """num2date raises ImportError when cftime is required but absent, and allows explicit Python datetime."""
    monkeypatch.setattr(compat_mod, "_load_cftime_optional", lambda: None)

    with pytest.raises(ImportError, match=r"cftime.*only_use_cftime_datetimes=False"):
        netcdfrust.num2date([0.0], "days since 2020-01-01")

    with pytest.raises(ImportError, match=r"cftime.*only_use_cftime_datetimes=False"):
        netcdfrust.num2date(
            [0.0],
            "days since 2020-01-01",
            calendar="proleptic_gregorian",
            only_use_cftime_datetimes=True,
            only_use_python_datetimes=False,
        )

    py_from_flag = netcdfrust.num2date(
        0.0,
        "days since 2020-01-01",
        only_use_cftime_datetimes=False,
    )
    assert isinstance(py_from_flag, dt.datetime)
    assert py_from_flag == dt.datetime(2020, 1, 1, 0, 0)

    py_from_python_flag = netcdfrust.num2date(
        0.0,
        "days since 2020-01-01",
        only_use_python_datetimes=True,
    )
    assert isinstance(py_from_python_flag, dt.datetime)
    assert py_from_python_flag == dt.datetime(2020, 1, 1, 0, 0)


def test_compat_h5py_file_rejects_unknown_kwargs(tmp_path: Path) -> None:
    """compat_h5py.File must raise TypeError naming any unexpected keyword arguments."""
    path = tmp_path / "unexpected_kwargs.h5"
    with pytest.raises(TypeError, match=r"bad_opt.*typo_arg"):
        compat_h5py.File(path, "w", typo_arg=1, bad_opt="x")


def test_group_create_variable_kwargs_validation(tmp_path: Path) -> None:
    """Group.createVariable rejects unknown kwargs with TypeError while allowing blosc_shuffle and blocksize."""
    path = tmp_path / "create_var_kwargs.nc"
    with netcdfrust.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 4)

        with pytest.raises(TypeError, match=r"extra_flag.*unknown_opt"):
            ds.createVariable("bad_var", "f4", ("x",), unknown_opt=True, extra_flag=123)

        # Allowed extra kwargs must not raise TypeError
        v_ok: Any = ds.createVariable(
            "ok_var",
            "f4",
            ("x",),
            blosc_shuffle=1,
            blocksize=0,
        )
        v_ok[:] = [1.0, 2.0, 3.0, 4.0]
        assert v_ok.name == "ok_var"
