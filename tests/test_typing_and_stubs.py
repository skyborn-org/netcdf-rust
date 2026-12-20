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


def test_import_does_not_load_numpy_or_xarray() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfrust.cli, netcdfx, netcdfx.cli\n"
        "bad = [m for m in ('numpy', 'xarray', 'dask', 'pandas') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
