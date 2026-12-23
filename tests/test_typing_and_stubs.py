"""AST-level ``.pyi`` parity and lazy-import hygiene for the netcdfrust package."""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import netcdfrust

PKG_DIR = pathlib.Path(netcdfrust.__file__).resolve().parent


def _stub_symbols() -> tuple[set[str], dict[str, set[str]]]:
    tree = ast.parse((PKG_DIR / "_netcdfrust_rs.pyi").read_text(encoding="utf-8"))
    top: set[str] = set()
    methods: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            top.add(node.name)
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    members.add(item.name)
            methods[node.name] = members
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top.add(node.target.id)
        elif isinstance(node, ast.FunctionDef):
            top.add(node.name)
    return top, methods


def test_stub_matches_extension_module() -> None:
    from netcdfrust import _netcdfrust_rs as ext

    top, methods = _stub_symbols()
    runtime_top = {n for n in dir(ext) if not n.startswith("_") or n == "__version__"}
    assert top == runtime_top, f"stub/runtime module symbols differ: {top ^ runtime_top}"
    for cls_name, stub_members in methods.items():
        cls = getattr(ext, cls_name)
        runtime_members = {n for n in vars(cls) if not n.startswith("_")}
        stub_public = {n for n in stub_members if not n.startswith("_")}
        assert stub_public == runtime_members, f"{cls_name}: {stub_public ^ runtime_members}"


def test_init_type_checking_matches_all() -> None:
    tree = ast.parse((PKG_DIR / "__init__.py").read_text(encoding="utf-8"))
    tc_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        tc_names.add(alias.asname or alias.name)
    all_names = set(netcdfrust.__all__)
    assert tc_names == all_names, f"TYPE_CHECKING vs __all__ differ: {tc_names ^ all_names}"


def test_import_does_not_load_numpy_or_xarray() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfrust.cli, netcdfx, netcdfx.cli\n"
        "bad = [m for m in (\n"
        "    'numpy', 'xarray', 'dask', 'pandas',\n"
        "    'netcdfrust.cflint', 'netcdfrust.extract', 'netcdfrust.optimize',\n"
        "    'netcdfrust.dlpack', 'netcdfrust.virtualizarr_plugin',\n"
        ") if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
