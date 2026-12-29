"""Compatibility alias package forwarding to the canonical ``netcdfrust`` package.

``netcdfrust`` is the canonical Python package name (with ``engine="netcdf-rust"``
for xarray and ``netcdf-rust`` as the primary CLI command). ``netcdfx`` is
retained as a lightweight compatibility alias whose public symbols and submodules
resolve directly to ``netcdfrust`` without duplicating code or eagerly importing
NumPy, xarray, Dask, or pandas.
"""

from __future__ import annotations

import importlib as _importlib
import importlib.abc as _importlib_abc
import importlib.machinery as _importlib_machinery
import importlib.util as _importlib_util
import sys as _sys
from typing import TYPE_CHECKING as _TYPE_CHECKING, Any as _Any

if _TYPE_CHECKING:
    from types import ModuleType as _ModuleType

    from netcdfrust import *  # noqa: F403
    from netcdfrust import __version__ as __version__

import netcdfrust as _netcdfrust

_ALIAS_PKG = "netcdfx"
_ALIAS_PREFIX = f"{_ALIAS_PKG}."
_TARGET_PKG = "netcdfrust"

__all__: list[str] = list(_netcdfrust.__all__)


def _find_target_spec(target_name: str) -> _importlib_machinery.ModuleSpec | None:
    try:
        return _importlib_util.find_spec(target_name)
    except (ModuleNotFoundError, ValueError):
        return None


class _NetcdfxAliasLoader(_importlib_abc.Loader):
    """Return the canonical ``netcdfrust`` module object for ``netcdfx.*``."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self._original_spec: _importlib_machinery.ModuleSpec | None = None

    def create_module(self, spec: _importlib_machinery.ModuleSpec) -> _ModuleType:
        del spec
        module = _importlib.import_module(self._target_name)
        self._original_spec = module.__spec__
        return module

    def exec_module(self, module: _ModuleType) -> None:
        # CPython's _init_module_attrs unconditionally assigns module.__spec__
        # to the alias spec after create_module; restore the canonical spec so
        # netcdfrust.<submod>.__spec__ and importlib.reload stay intact.
        if self._original_spec is not None:
            try:
                module.__spec__ = self._original_spec
            except AttributeError:
                pass


class _NetcdfxAliasFinder(_importlib_abc.MetaPathFinder):
    """Map ``netcdfx.<submodule>`` imports onto ``netcdfrust.<submodule>``."""

    _netcdfx_alias_target = _TARGET_PKG

    def find_spec(
        self,
        fullname: str,
        path: _Any = None,
        target: _Any = None,
    ) -> _importlib_machinery.ModuleSpec | None:
        del path, target
        if not fullname.startswith(_ALIAS_PREFIX):
            return None
        target_name = f"{_TARGET_PKG}.{fullname[len(_ALIAS_PREFIX) :]}"
        existing = _sys.modules.get(target_name)
        if existing is not None:
            existing_spec = getattr(existing, "__spec__", None)
            origin = existing_spec.origin if existing_spec is not None else None
            is_pkg = existing_spec is not None and existing_spec.submodule_search_locations is not None
            return _importlib_machinery.ModuleSpec(
                fullname,
                _NetcdfxAliasLoader(target_name),
                origin=origin,
                is_package=is_pkg,
            )
        target_spec = _find_target_spec(target_name)
        if target_spec is None:
            return None
        return _importlib_machinery.ModuleSpec(
            fullname,
            _NetcdfxAliasLoader(target_name),
            origin=target_spec.origin,
            is_package=target_spec.submodule_search_locations is not None,
        )


def _install_alias_finder() -> None:
    if not any(getattr(finder, "_netcdfx_alias_target", None) == _TARGET_PKG for finder in _sys.meta_path):
        _sys.meta_path.insert(0, _NetcdfxAliasFinder())


_install_alias_finder()


def __getattr__(name: str) -> _Any:
    try:
        value = getattr(_netcdfrust, name)
    except AttributeError:
        if name.startswith("__") and name.endswith("__"):
            raise
        if _find_target_spec(f"{_TARGET_PKG}.{name}") is not None:
            value = _importlib.import_module(f"{__name__}.{name}")
            globals()[name] = value
            return value
        raise
    if name in __all__:
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((set(globals()) - {"annotations"}) | set(__all__))
