"""Build the netcdf-rust static landing portal and MkDocs Material /reference/ subsite.

Pure-Python build script: extracts Python APIs statically from source modules
and PEP 561 ``.pyi`` stubs (via Griffe / mkdocstrings with ``allow_inspection:
false``) and introspects the ``argparse`` CLI without compiling Rust.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
SRC_DIR = REPO_ROOT / "src"
REPO_URL = "https://github.com/skyborn-org/netcdf-rust"

STATIC_ROOT_FILES = ("index.html", "atlas.html", "tokens.css", "styles.css", "app.js", ".nojekyll")

GUIDES: list[tuple[str, str, Path]] = [
    ("architecture", "Architecture", DOCS_DIR / "architecture.md"),
    ("benchmarks", "Benchmarks", DOCS_DIR / "benchmarks.md"),
    ("doctor", "Runtime Diagnostics (doctor)", DOCS_DIR / "doctor.md"),
    ("fuzzing", "Fuzzing & Security Limits", DOCS_DIR / "fuzzing.md"),
    ("lossy-codecs", "Scientific Lossy Codecs (ZFP & SZ3)", DOCS_DIR / "lossy-codecs.md"),
    ("remote-tls", "Remote TLS & Cloud Signing", DOCS_DIR / "remote-tls.md"),
    ("external-validation", "External C-Oracle Validation", DOCS_DIR / "external-validation.md"),
    ("writer-maturity-matrix", "Writer Maturity Matrix", DOCS_DIR / "writer_maturity_matrix.md"),
    ("crates-architecture", "Workspace Crate Architecture", REPO_ROOT / "ARCHITECTURE.md"),
]

API_MODULES: list[tuple[str, str, str]] = [
    ("overview", "Top-Level Package (netcdfrust)", "netcdfrust"),
    ("netcdfx", "Short Alias (netcdfx)", "netcdfx"),
    ("dataset", "Dataset & Openers", "netcdfrust.dataset"),
    ("mfdataset", "Multi-File Datasets", "netcdfrust.mfdataset"),
    ("mfdatatree", "Multi-File DataTrees", "netcdfrust.mfdatatree"),
    ("write", "Streaming NetCDF Writer", "netcdfrust.write"),
    ("compat", "netCDF4-python Compatibility", "netcdfrust.compat"),
    ("compat-h5py", "h5py Compatibility", "netcdfrust.compat_h5py"),
    ("xarray-plugin", "xarray Backend Engine", "netcdfrust.xarray_plugin"),
    ("remote", "Remote HTTP/S3/GCS & Async", "netcdfrust.remote"),
    ("budget", "Resource Budgets & Chunk Cache", "netcdfrust.budget"),
    ("session", "Planned Sessions", "netcdfrust.session"),
    ("ops", "File Operations & Validation", "netcdfrust.ops"),
    ("optimize", "Layout & Codec Optimizer", "netcdfrust.optimize"),
    ("cflint", "CF-Conventions & Archival Lint", "netcdfrust.cflint"),
    ("extract", "Point, Trajectory & Mask Extraction", "netcdfrust.extract"),
    ("catalog", "SQLite Metadata Catalog", "netcdfrust.catalog"),
    ("dataframe", "Arrow, Parquet, Polars & DuckDB", "netcdfrust.dataframe"),
    ("dlpack", "DLPack & GPU Chunk DMA", "netcdfrust.dlpack"),
    ("manifest", "Chunk Manifests & Kerchunk", "netcdfrust.manifest"),
    ("virtualizarr-plugin", "VirtualiZarr v2 & Icechunk", "netcdfrust.virtualizarr_plugin"),
    ("time-decode", "CF & WRF Time Decoding", "netcdfrust.time_decode"),
    ("diagnostics", "Runtime Diagnostics (doctor)", "netcdfrust.diagnostics"),
    ("native-rust-core", "Native Rust Core Stubs (_netcdfrust_rs)", "netcdfrust._netcdfrust_rs"),
]


def _read_version() -> str:
    cargo = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo, flags=re.MULTILINE)
    return match.group(1) if match else "0.0.0"


def _copy_static_root(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in STATIC_ROOT_FILES:
        src = DOCS_DIR / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
    assets_src = DOCS_DIR / "assets"
    assets_dst = output_dir / "assets"
    if assets_src.exists():
        if assets_dst.exists():
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)


def _rewrite_guide_links(text: str, known_slugs: dict[str, str]) -> str:
    """Normalize intra-guide and repository-root links so strict MkDocs builds pass."""

    def _replace(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#", "mailto:", "assets/")):
            return match.group(0)
        path_part, sep, frag = target.partition("#")
        suffix = f"#{frag}" if sep else ""
        clean = path_part.lstrip("./")
        if clean.startswith("../"):
            clean = clean[3:]
        if clean.startswith("docs/assets/"):
            return f"[{label}](assets/{clean.removeprefix('docs/assets/')}{suffix})"
        if clean.startswith("docs/"):
            clean = clean.removeprefix("docs/")
        if clean in known_slugs:
            return f"[{label}]({known_slugs[clean]}.md{suffix})"
        repo_path = path_part.lstrip("./")
        if repo_path.startswith("../"):
            repo_path = repo_path[3:]
        return f"[{label}]({REPO_URL}/blob/main/{repo_path}{suffix})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _replace, text)


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _format_option_default(action: argparse.Action) -> str:
    default = action.default
    if default is None or default is argparse.SUPPRESS:
        return "—"
    return f"`{default}`"


def _render_parser_section(parser: argparse.ArgumentParser, heading_level: int = 2) -> str:
    lines: list[str] = []
    usage = parser.format_usage().strip()
    if usage.startswith("usage: "):
        usage = usage[len("usage: ") :]
    lines.append("```bash")
    lines.append(usage)
    lines.append("```")
    lines.append("")
    if parser.description:
        lines.append(parser.description.strip())
        lines.append("")

    positionals: list[argparse.Action] = []
    optionals: list[argparse.Action] = []
    nested_sub: argparse._SubParsersAction[Any] | None = None

    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            nested_sub = action
            continue
        if action.option_strings:
            optionals.append(action)
        else:
            positionals.append(action)

    hashes = "#" * heading_level
    if positionals:
        lines.append(f"{hashes} Positional Arguments")
        lines.append("")
        lines.append("| Argument | Description |")
        lines.append("| :--- | :--- |")
        for act in positionals:
            name = str(act.metavar or act.dest)
            lines.append(f"| `{name}` | {_escape_md_cell(act.help or '')} |")
        lines.append("")

    if optionals:
        lines.append(f"{hashes} Options")
        lines.append("")
        lines.append("| Flag | Default | Description |")
        lines.append("| :--- | :--- | :--- |")
        for act in optionals:
            flags = ", ".join(f"`{opt}`" for opt in act.option_strings)
            if act.choices:
                choices_str = ", ".join(str(c) for c in act.choices)
                help_raw = f"{act.help or ''} (choices: {choices_str})".strip()
            else:
                help_raw = act.help or ""
            lines.append(f"| {flags} | {_format_option_default(act)} | {_escape_md_cell(help_raw)} |")
        lines.append("")

    if nested_sub is not None:
        lines.append(f"{hashes} Subcommands")
        lines.append("")
        for sub_name, sub_parser in nested_sub.choices.items():
            lines.append(f"{'#' * (heading_level + 1)} `{sub_name}`")
            lines.append("")
            lines.append(_render_parser_section(sub_parser, heading_level=heading_level + 2))

    return "\n".join(lines).strip() + "\n"


def _generate_cli_docs(docs_root: Path, version: str) -> list[tuple[str, str]]:
    sys.path.insert(0, str(SRC_DIR))
    if "netcdfrust._netcdfrust_rs" not in sys.modules:
        stub = types.ModuleType("netcdfrust._netcdfrust_rs")
        stub.__version__ = version  # type: ignore[attr-defined]
        sys.modules["netcdfrust._netcdfrust_rs"] = stub

    cli_mod = importlib.import_module("netcdfrust.cli")
    parser: argparse.ArgumentParser = cli_mod._build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    help_map: dict[str, str] = {}
    for choice_action in sub_action._choices_actions:
        help_map[choice_action.dest] = choice_action.help or ""

    cli_dir = docs_root / "cli"
    cli_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# CLI Reference (`ncx` / `netcdf-rust` / `netcdfx`)",
        "",
        "Pure-Rust command-line interface installed alongside the Python package (zero `libnetcdf` or `nco` binaries required).",
        "",
        "```bash",
        "ncx <command> [options]",
        "netcdf-rust <command> [options]",
        "netcdfx <command> [options]",
        "```",
        "",
        "## Subcommands",
        "",
        "| Command | Description |",
        "| :--- | :--- |",
    ]

    nav_entries: list[tuple[str, str]] = [("Overview", "cli/index.md")]
    for cmd_name, cmd_parser in sub_action.choices.items():
        summary = _escape_md_cell(help_map.get(cmd_name, cmd_parser.description or ""))
        index_lines.append(f"| [`ncx {cmd_name}`]({cmd_name}.md) | {summary} |")
        page_lines = [
            f"# `ncx {cmd_name}`",
            "",
            summary,
            "",
            _render_parser_section(cmd_parser, heading_level=2),
        ]
        (cli_dir / f"{cmd_name}.md").write_text("\n".join(page_lines), encoding="utf-8")
        nav_entries.append((cmd_name, f"cli/{cmd_name}.md"))

    (cli_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries


def _generate_api_docs(docs_root: Path) -> list[tuple[str, str]]:
    api_dir = docs_root / "api"
    api_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# Python API Reference",
        "",
        "API signatures and docstrings below are statically extracted from `src/netcdfrust/`, `src/netcdfx/`, and the PEP 561 stub `src/netcdfrust/_netcdfrust_rs.pyi`.",
        "",
        "## Modules",
        "",
        "| Module | Description |",
        "| :--- | :--- |",
    ]

    nav_entries: list[tuple[str, str]] = [("API Index", "api/index.md")]
    for slug, title, module_path in API_MODULES:
        index_lines.append(f"| [`{module_path}`]({slug}.md) | {title} |")
        page = "\n".join(
            [
                f"# {title}",
                "",
                f"::: {module_path}",
                "    options:",
                "      show_root_heading: true",
                "      show_root_full_path: true",
                "      show_source: false",
                "      members_order: source",
                "      merge_init_into_class: true",
                "      separate_signature: true",
                "      show_signature_annotations: true",
                "",
            ]
        )
        (api_dir / f"{slug}.md").write_text(page, encoding="utf-8")
        nav_entries.append((title, f"api/{slug}.md"))

    (api_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries


def _generate_guides(docs_root: Path) -> list[tuple[str, str]]:
    guides_dir = docs_root / "guides"
    guides_dir.mkdir(parents=True, exist_ok=True)

    assets_dst = guides_dir / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    for svg_path in (DOCS_DIR / "assets").glob("*.svg"):
        shutil.copy2(svg_path, assets_dst / svg_path.name)

    known_slugs: dict[str, str] = {src_path.name: slug for slug, _title, src_path in GUIDES}
    known_slugs["ARCHITECTURE.md"] = "crates-architecture"
    known_slugs["writer_maturity_matrix.md"] = "writer-maturity-matrix"

    nav_entries: list[tuple[str, str]] = []
    for slug, title, src_path in GUIDES:
        raw = src_path.read_text(encoding="utf-8")
        content = _rewrite_guide_links(raw, known_slugs)
        (guides_dir / f"{slug}.md").write_text(content, encoding="utf-8")
        nav_entries.append((title, f"guides/{slug}.md"))

    return nav_entries


def _write_home_page(docs_root: Path, version: str, cli_count: int) -> None:
    home = f"""# netcdf-rust Reference Documentation

Welcome to the searchable reference documentation for **netcdf-rust** (`v{version}`, short alias `import netcdfx`), the pure-Rust NetCDF-3/4 reader, writer, CLI, and `xarray` backend.

<div class="grid cards" markdown>

-   **Technical Guides**

    Read all 9 in-site architecture, benchmark, codec (`ZFP`/`SZ3`), remote TLS, C-oracle validation, fuzzing, and writer maturity guides.

    [Browse Guides](guides/architecture.md)

-   **Python API Reference**

    Full signatures, type annotations, and docstrings for `netcdfrust`, `netcdfx`, every public submodule, and the native `_netcdfrust_rs` Rust stub.

    [Browse Python API](api/index.md)

-   **CLI Reference ({cli_count} Commands)**

    Complete usage synopses, positional arguments, and option tables for every `ncx` / `netcdf-rust` subcommand (`info`, `dump`, `rechunk`, `extract`, `optimize`, `catalog`, `doctor`, and more).

    [Browse CLI Commands](cli/index.md)

-   **Landing Page & Architecture Atlas**

    Return to the interactive launch portal or explore the zoomable 15-crate & 16-codec blueprint canvas.

    <a href="../">Landing Page</a> · <a href="../atlas.html">Architecture Atlas</a>

</div>
"""
    (docs_root / "index.md").write_text(home, encoding="utf-8")


def _stage_a11y_assets(docs_root: Path) -> None:
    for rel_path in (Path("stylesheets/a11y.css"), Path("javascripts/a11y.js")):
        src = DOCS_DIR / rel_path
        dst = docs_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_mkdocs_config(
    stage_dir: Path,
    guide_nav: list[tuple[str, str]],
    api_nav: list[tuple[str, str]],
    cli_nav: list[tuple[str, str]],
) -> Path:
    def _yaml_nav(items: list[tuple[str, str]], indent: int = 4) -> str:
        pad = " " * indent
        return "\n".join(f'{pad}- "{label}": {path}' for label, path in items)

    config = f"""site_name: netcdf-rust Documentation
site_description: Pure-Rust NetCDF-3/4 reader, writer, CLI, and zero-lock xarray backend
repo_name: skyborn-org/netcdf-rust
repo_url: {REPO_URL}
docs_dir: docs
use_directory_urls: true

theme:
  name: material
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: teal
      accent: deep orange
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: teal
      accent: deep orange
      toggle:
        icon: material/brightness-4
        name: Switch to light mode
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.top
    - navigation.indexes
    - search.suggest
    - search.highlight
    - content.code.copy

plugins:
  - search
  - mkdocstrings:
      default_handler: python
      handlers:
        python:
          paths:
            - "{SRC_DIR.as_posix()}"
          options:
            allow_inspection: false
            docstring_style: numpy
            show_source: false
            show_root_heading: true
            merge_init_into_class: true
            separate_signature: true
            show_signature_annotations: true

markdown_extensions:
  - admonition
  - attr_list
  - md_in_html
  - tables
  - toc:
      permalink: true
  - pymdownx.details
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.superfences

extra_css:
  - stylesheets/a11y.css

extra_javascript:
  - javascripts/a11y.js

nav:
  - Home: index.md
  - Guides:
{_yaml_nav(guide_nav)}
  - Python API:
{_yaml_nav(api_nav)}
  - CLI Reference:
{_yaml_nav(cli_nav)}
"""
    cfg_path = stage_dir / "mkdocs.yml"
    cfg_path.write_text(config, encoding="utf-8")
    return cfg_path


def build_docs(output_dir: Path) -> None:
    version = _read_version()
    _copy_static_root(output_dir)

    with tempfile.TemporaryDirectory(prefix="netcdf-rust-docs-") as tmp:
        stage_dir = Path(tmp)
        docs_root = stage_dir / "docs"
        docs_root.mkdir(parents=True, exist_ok=True)

        guide_nav = _generate_guides(docs_root)
        api_nav = _generate_api_docs(docs_root)
        cli_nav = _generate_cli_docs(docs_root, version)
        _write_home_page(docs_root, version, cli_count=len(cli_nav) - 1)
        _stage_a11y_assets(docs_root)
        cfg_path = _write_mkdocs_config(stage_dir, guide_nav, api_nav, cli_nav)

        site_dir = output_dir / "reference"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "mkdocs",
                "build",
                "--strict",
                "-f",
                str(cfg_path),
                "-d",
                str(site_dir),
            ],
            check=True,
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build netcdf-rust landing page and MkDocs reference subsite."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination HTML directory (e.g. $READTHEDOCS_OUTPUT/html).",
    )
    args = parser.parse_args(argv)
    build_docs(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
