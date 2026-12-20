"""Alias parity, lazy startup, submodule identity, CLI, xarray engine, and wheel checks for ``netcdfx``."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import xarray as xr

import netcdfrust
import netcdfx


def _run_py(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def test_netcdfx_lazy_import_and_find_spec_hygiene() -> None:
    code = (
        "import importlib.util, sys\n"
        "import netcdfx\n"
        "assert importlib.util.find_spec('netcdfx.compat') is not None\n"
        "assert importlib.util.find_spec('netcdfx.xarray_plugin') is not None\n"
        "assert importlib.util.find_spec('netcdfx.nonexistent_submod') is None\n"
        "import netcdfx.cli\n"
        "bad = [m for m in ('numpy', 'xarray', 'dask', 'pandas') if m in sys.modules]\n"
        "assert not bad, f'eagerly imported: {bad}'\n"
    )
    res = _run_py(code)
    assert res.returncode == 0, res.stderr


def test_netcdfx_public_identity_and_dir() -> None:
    assert netcdfx.__version__ == netcdfrust.__version__
    assert netcdfx.open is netcdfrust.open
    assert netcdfx.Dataset is netcdfrust.Dataset
    assert netcdfx.__all__ == netcdfrust.__all__

    public_dir = {name for name in dir(netcdfx) if not name.startswith("_")}
    expected_public = {name for name in netcdfrust.__all__ if not name.startswith("_")}
    assert public_dir == expected_public
    assert "__version__" in dir(netcdfx)

    for name in netcdfrust.__all__:
        assert getattr(netcdfx, name) is getattr(netcdfrust, name), f"identity mismatch for {name}"

    with pytest.raises(AttributeError):
        _ = netcdfx.definitely_not_a_real_symbol


def test_netcdfx_submodule_aliasing_both_orders() -> None:
    # Alias imported before canonical submodule.
    code_alias_first = (
        "import sys\n"
        "import netcdfx.compat\n"
        "from netcdfx.xarray_plugin import NetcdfRustBackendEntrypoint\n"
        "import netcdfrust.compat\n"
        "import netcdfrust.xarray_plugin\n"
        "assert sys.modules['netcdfx.compat'] is sys.modules['netcdfrust.compat']\n"
        "assert sys.modules['netcdfx.xarray_plugin'] is sys.modules['netcdfrust.xarray_plugin']\n"
        "assert netcdfx.compat.__spec__ is not None\n"
        "assert netcdfx.compat.__spec__.name == 'netcdfrust.compat'\n"
        "assert netcdfx.xarray_plugin.__spec__ is not None\n"
        "assert netcdfx.xarray_plugin.__spec__.name == 'netcdfrust.xarray_plugin'\n"
        "assert NetcdfRustBackendEntrypoint is netcdfrust.xarray_plugin.NetcdfRustBackendEntrypoint\n"
    )
    res = _run_py(code_alias_first)
    assert res.returncode == 0, res.stderr

    # Canonical submodule imported before alias (must reuse without double execution).
    code_canonical_first = (
        "import importlib, sys\n"
        "import netcdfrust.budget\n"
        "mod_before = sys.modules['netcdfrust.budget']\n"
        "import netcdfx.budget\n"
        "assert sys.modules['netcdfx.budget'] is mod_before\n"
        "assert netcdfx.budget is netcdfrust.budget\n"
        "assert netcdfx.budget.__spec__ is not None\n"
        "assert netcdfx.budget.__spec__.name == 'netcdfrust.budget'\n"
        "assert importlib.import_module('netcdfx.ops') is importlib.import_module('netcdfrust.ops')\n"
        "assert importlib.import_module('netcdfx._netcdfrust_rs') is netcdfrust._netcdfrust_rs\n"
        "assert netcdfrust._netcdfrust_rs.__spec__ is not None\n"
        "assert netcdfrust._netcdfrust_rs.__spec__.name == 'netcdfrust._netcdfrust_rs'\n"
    )
    res = _run_py(code_canonical_first)
    assert res.returncode == 0, res.stderr


def test_netcdfx_attribute_submodule_missing_and_reload() -> None:
    code = (
        "import importlib, sys\n"
        "import netcdfx\n"
        "assert 'netcdfrust.diagnostics' not in sys.modules\n"
        "diag_mod = netcdfx.diagnostics\n"
        "assert diag_mod is sys.modules['netcdfrust.diagnostics']\n"
        "assert sys.modules['netcdfx.diagnostics'] is diag_mod\n"
        "try:\n"
        "    import netcdfx.nonexistent_submod\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected ModuleNotFoundError')\n"
        "count_before = sum(1 for f in sys.meta_path if getattr(f, '_netcdfx_alias_target', None) == 'netcdfrust')\n"
        "importlib.reload(netcdfx)\n"
        "count_after = sum(1 for f in sys.meta_path if getattr(f, '_netcdfx_alias_target', None) == 'netcdfrust')\n"
        "assert count_before == 1 and count_after == 1, (count_before, count_after)\n"
        "try:\n"
        "    importlib.util.find_spec('netcdfx.nonexistent_submod.nested')\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected ModuleNotFoundError')\n"
    )
    res = _run_py(code)
    assert res.returncode == 0, res.stderr


def test_netcdfx_xarray_engine_and_entrypoint(tmp_path: pathlib.Path) -> None:
    eps = {
        ep.name: ep.value
        for ep in importlib.metadata.entry_points(group="xarray.backends")
    }
    assert eps.get("netcdfx") == "netcdfrust.xarray_plugin:NetcdfRustBackendEntrypoint"

    target = tmp_path / "sample.nc"
    src = xr.Dataset(
        {"t2m": (("time", "x"), np.arange(6, dtype=np.float32).reshape(2, 3))},
        coords={"time": [0, 1], "x": [10.0, 20.0, 30.0]},
    )
    netcdfx.to_netcdf(src, target, format="NETCDF4")
    with xr.open_dataset(target, engine="netcdfx") as ds:
        xr.testing.assert_identical(ds.load(), src)


def test_netcdfx_cli_entrypoint_and_script() -> None:
    scripts = {
        ep.name: ep.value
        for ep in importlib.metadata.entry_points(group="console_scripts")
    }
    assert scripts.get("netcdfx") == "netcdfrust.cli:main"

    exe = shutil.which("netcdfx")
    assert exe is not None, "netcdfx console script not found on PATH"
    res = subprocess.run([exe, "--version"], check=True, capture_output=True, text=True)
    assert res.stdout.strip() == f"netcdf-rust {netcdfx.__version__}"

    code = (
        "import sys\n"
        "from netcdfx.cli import main\n"
        "assert 'numpy' not in sys.modules and 'xarray' not in sys.modules\n"
        "assert callable(main)\n"
    )
    res_lazy = _run_py(code)
    assert res_lazy.returncode == 0, res_lazy.stderr


def test_installed_package_and_optional_wheel_layout() -> None:
    dist = importlib.metadata.distribution("netcdf-rust")
    files = [str(f) for f in (dist.files or ())]
    if "netcdfx/__init__.py" in files:
        assert "netcdfrust/__init__.py" in files
        assert "netcdfx/py.typed" in files
        ext_files = [
            f
            for f in files
            if "_netcdfrust_rs" in f and f.endswith((".so", ".pyd", ".dylib"))
        ]
        assert len(ext_files) == 1, f"expected single compiled extension, got {ext_files}"

    wheel_env = os.environ.get("NETCDFX_WHEEL_PATH")
    if wheel_env:
        wheel_path = pathlib.Path(wheel_env)
        assert wheel_path.is_file(), wheel_path
        assert wheel_path.stat().st_size <= 6 * 1024 * 1024
        with zipfile.ZipFile(wheel_path) as zf:
            names = zf.namelist()
        assert "netcdfrust/__init__.py" in names
        assert "netcdfx/__init__.py" in names
        assert "netcdfx/py.typed" in names
        ext_entries = [
            n
            for n in names
            if "_netcdfrust_rs" in n and n.endswith((".so", ".pyd", ".dylib"))
        ]
        assert len(ext_entries) == 1, f"expected single .so in wheel, got {ext_entries}"
