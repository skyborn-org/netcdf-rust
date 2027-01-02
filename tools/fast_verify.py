#!/usr/bin/env python3
"""Diff-aware verification planner and CI test selector for netcdf-rust."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import fnmatch
import importlib.util
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

PURE_RUST_CRATES: tuple[str, ...] = (
    "hdf5-core",
    "hdf5-reader",
    "hdf5-writer",
    "io-guard",
    "netcdf-cdl",
    "netcdf-core",
    "netcdf-dap",
    "netcdf-nczarr",
    "netcdf-ops",
    "netcdf-parallel",
    "netcdf-planner",
    "netcdf-reader",
    "netcdf-writer",
)

STANDALONE_C_ABI_CRATE = "netcdf-c-abi"
STANDALONE_WASM_CRATE = "netcdf-wasm"
PYTHON_EXT_CRATE = "netcdf-rust-py"

# Direct intra-repository crate dependencies: crate -> crates it depends on.
DIRECT_CRATE_DEPS: dict[str, tuple[str, ...]] = {
    "hdf5-core": (),
    "io-guard": (),
    "netcdf-core": (),
    "netcdf-dap": (),
    "netcdf-parallel": (),
    "netcdf-nczarr": ("hdf5-core", "netcdf-parallel"),
    "hdf5-reader": ("hdf5-core", "io-guard", "netcdf-parallel"),
    "hdf5-writer": ("hdf5-core", "hdf5-reader", "io-guard", "netcdf-parallel"),
    "netcdf-planner": ("io-guard",),
    "netcdf-reader": (
        "io-guard",
        "netcdf-core",
        "netcdf-parallel",
        "hdf5-reader",
        "netcdf-nczarr",
        "netcdf-dap",
    ),
    "netcdf-writer": (
        "io-guard",
        "netcdf-core",
        "hdf5-reader",
        "hdf5-writer",
        "netcdf-reader",
    ),
    "netcdf-cdl": ("netcdf-reader", "netcdf-writer"),
    "netcdf-ops": (
        "hdf5-core",
        "hdf5-reader",
        "hdf5-writer",
        "netcdf-reader",
        "netcdf-writer",
    ),
    PYTHON_EXT_CRATE: (
        "netcdf-cdl",
        "netcdf-ops",
        "netcdf-core",
        "netcdf-planner",
        "netcdf-reader",
    ),
    STANDALONE_C_ABI_CRATE: ("netcdf-core", "netcdf-reader", "netcdf-writer"),
    STANDALONE_WASM_CRATE: (
        "hdf5-reader",
        "netcdf-cdl",
        "netcdf-core",
        "netcdf-reader",
        "netcdf-writer",
    ),
}


def _build_reverse_closure() -> dict[str, tuple[str, ...]]:
    reverse: dict[str, list[str]] = {crate: [] for crate in DIRECT_CRATE_DEPS}
    for crate, deps in DIRECT_CRATE_DEPS.items():
        for dep in deps:
            reverse[dep].append(crate)

    closures: dict[str, tuple[str, ...]] = {}
    for root in DIRECT_CRATE_DEPS:
        seen = {root}
        stack = [root]
        while stack:
            cur = stack.pop()
            for downstream in reverse.get(cur, ()):
                if downstream not in seen:
                    seen.add(downstream)
                    stack.append(downstream)
        closures[root] = tuple(sorted(seen))
    return closures


CRATE_DEPENDENTS: dict[str, tuple[str, ...]] = _build_reverse_closure()

DOCS_ONLY_GLOBS: tuple[str, ...] = (
    "docs/*",
    "docs/**",
    "tools/promo/*",
    "tools/promo/**",
    ".readthedocs.yaml",
    "README.md",
    "ARCHITECTURE.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "AGENTS.md",
    "LICENSE*",
    "NOTICE",
    "CITATION.cff",
    "llms.txt",
    "llms-full.txt",
    "*.md",
    ".gitattributes",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/*",
    ".github/ISSUE_TEMPLATE/**",
    ".github/dependabot.yml",
    "fuzz/README.md",
    "tools/build_docs.py",
    "tools/check_contrast.py",
)

DOCS_BUILD_GLOBS: tuple[str, ...] = (
    "docs/*",
    "docs/**",
    "*.md",
    ".readthedocs.yaml",
    "tools/build_docs.py",
    "tools/check_*contrast.py",
    "src/*",
    "src/**",
    "Cargo.toml",
    ".github/workflows/ci.yml",
)

CONTRAST_CHECK_GLOBS: tuple[str, ...] = (
    "docs/*",
    "docs/**",
    "tools/check_*contrast.py",
    "src/netcdfrust/dataset.py",
    "src/netcdfrust/compat.py",
    "src/netcdfrust/compat_h5py.py",
)

GLOBAL_TRIGGER_GLOBS: tuple[str, ...] = (
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "clippy.toml",
    "deny.toml",
    ".cargo/*",
    ".cargo/**",
    ".github/workflows/ci.yml",
    "tools/fast_verify.py",
)

FULL_RUST_OS_MATRIX: tuple[str, ...] = (
    "ubuntu-24.04",
    "ubuntu-24.04-arm",
    "windows-latest",
)
FAST_RUST_OS_MATRIX: tuple[str, ...] = ("ubuntu-24.04",)

FULL_PYTHON_MATRIX: tuple[dict[str, str], ...] = (
    {"os": "ubuntu-24.04", "python-version": "3.10"},
    {"os": "ubuntu-24.04", "python-version": "3.12"},
    {"os": "ubuntu-24.04", "python-version": "3.14"},
    {"os": "ubuntu-24.04-arm", "python-version": "3.12"},
    {"os": "windows-latest", "python-version": "3.12"},
)
FAST_PYTHON_MATRIX: tuple[dict[str, str], ...] = ({"os": "ubuntu-24.04", "python-version": "3.12"},)

RUFF_TARGETS: tuple[str, ...] = ("src", "tests", "tools", "benchmarks")
MYPY_TARGETS: tuple[str, ...] = ("src/netcdfrust", "src/netcdfx")
MYPY_PYTHON_VERSIONS: tuple[str, ...] = ("3.10", "3.12")
CPD_THRESHOLD: str = "0.2"

NO_DEFAULT_FEATURES_CRATES: tuple[str, ...] = (
    "hdf5-reader",
    "hdf5-writer",
    "netcdf-reader",
    "netcdf-writer",
    "netcdf-cdl",
    "netcdf-ops",
    "netcdf-nczarr",
)

TIER1_CLIPPY_FLAGS: tuple[str, ...] = (
    "-A",
    "clippy::all",
    "-D",
    "clippy::correctness",
    "-D",
    "clippy::suspicious",
    "-D",
    "clippy::todo",
    "-D",
    "clippy::unimplemented",
    "-D",
    "clippy::disallowed_methods",
    "-D",
    "clippy::undocumented_unsafe_blocks",
    "-D",
    "warnings",
)
TIER2_CLIPPY_FLAGS: tuple[str, ...] = (
    "-A",
    "clippy::all",
    "-D",
    "clippy::correctness",
    "-D",
    "clippy::suspicious",
    "-D",
    "clippy::perf",
    "-D",
    "clippy::panic",
    "-D",
    "clippy::panic_in_result_fn",
    "-D",
    "clippy::unwrap_used",
    "-D",
    "clippy::expect_used",
    "-D",
    "clippy::checked_conversions",
    "-D",
    "clippy::undocumented_unsafe_blocks",
    "-D",
    "clippy::todo",
    "-D",
    "clippy::unimplemented",
    "-D",
    "clippy::disallowed_methods",
    "-D",
    "warnings",
)


@dataclass(frozen=True)
class CommandSpec:
    """Single subprocess command with optional working directory and env overrides."""

    argv: tuple[str, ...]
    cwd: pathlib.Path | None = None
    env: tuple[tuple[str, str], ...] = ()

    def format_display(self) -> str:
        """Render a readable shell-escaped summary string."""
        prefix_parts: list[str] = []
        if self.cwd is not None and self.cwd != REPO_ROOT:
            try:
                rel = self.cwd.relative_to(REPO_ROOT)
            except ValueError:
                rel = self.cwd
            prefix_parts.append(f"(cd {shlex.quote(rel.as_posix())} &&")
        for key, value in self.env:
            prefix_parts.append(f"{key}={shlex.quote(value)}")
        cmd_str = shlex.join(self.argv)
        if self.cwd is not None and self.cwd != REPO_ROOT:
            return f"{' '.join(prefix_parts)} {cmd_str})"
        if prefix_parts:
            return f"{' '.join(prefix_parts)} {cmd_str}"
        return cmd_str


@dataclass(frozen=True)
class VerificationPlan:
    """Computed CI / local verification routing plan."""

    tier: str
    rust_quality: bool
    rust_test: bool
    rust_crates: tuple[str, ...]
    rust_test_args: str
    standalone_c_abi: bool
    standalone_wasm: bool
    clippy_targets: tuple[str, ...]
    type_check: bool
    python_test: bool
    oracle_parity: bool
    regression_gate: bool
    free_threaded_test: bool
    docs_build: bool
    contrast_check: bool
    full_ci: bool
    use_full_matrix: bool
    rust_os_matrix: tuple[str, ...]
    python_matrix: tuple[dict[str, str], ...]
    changed_files: tuple[str, ...]

    def to_github_outputs(self) -> dict[str, str]:
        """Serialize outputs as GitHub Actions step key/value pairs."""
        return {
            "tier": self.tier,
            "rust_quality": _bool_str(self.rust_quality),
            "rust_test": _bool_str(self.rust_test),
            "rust_crates": json.dumps(list(self.rust_crates), separators=(",", ":")),
            "rust_test_args": self.rust_test_args,
            "standalone_c_abi": _bool_str(self.standalone_c_abi),
            "standalone_wasm": _bool_str(self.standalone_wasm),
            "type_check": _bool_str(self.type_check),
            "python_test": _bool_str(self.python_test),
            "oracle_parity": _bool_str(self.oracle_parity),
            "regression_gate": _bool_str(self.regression_gate),
            "free_threaded_test": _bool_str(self.free_threaded_test),
            "docs_build": _bool_str(self.docs_build),
            "full_ci": _bool_str(self.full_ci),
            "use_full_matrix": _bool_str(self.use_full_matrix),
            "rust_os_matrix": json.dumps(list(self.rust_os_matrix), separators=(",", ":")),
            "python_matrix": json.dumps(list(self.python_matrix), separators=(",", ":")),
        }

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary dict."""
        return {
            "tier": self.tier,
            "rust_quality": self.rust_quality,
            "rust_test": self.rust_test,
            "rust_crates": list(self.rust_crates),
            "rust_test_args": self.rust_test_args,
            "standalone_c_abi": self.standalone_c_abi,
            "standalone_wasm": self.standalone_wasm,
            "clippy_targets": list(self.clippy_targets),
            "type_check": self.type_check,
            "python_test": self.python_test,
            "oracle_parity": self.oracle_parity,
            "regression_gate": self.regression_gate,
            "free_threaded_test": self.free_threaded_test,
            "docs_build": self.docs_build,
            "contrast_check": self.contrast_check,
            "full_ci": self.full_ci,
            "use_full_matrix": self.use_full_matrix,
            "rust_os_matrix": list(self.rust_os_matrix),
            "python_matrix": list(self.python_matrix),
            "changed_files": list(self.changed_files),
        }


def _bool_str(flag: bool) -> str:
    return "true" if flag else "false"


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _matches_any(path: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in globs)


def _format_rust_test_args(rust_crates: Sequence[str]) -> str:
    if not rust_crates:
        return ""
    if set(rust_crates) == set(PURE_RUST_CRATES):
        return f"--workspace --exclude {PYTHON_EXT_CRATE}"
    return " ".join(f"-p {crate}" for crate in sorted(rust_crates))


def _normalize_path(raw: str) -> str:
    norm = raw.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def build_verification_plan(
    changed_files: Sequence[str],
    *,
    event_name: str,
    repo_private: bool = False,
    input_full_matrix: bool = True,
    pr_has_full_ci_label: bool = False,
) -> VerificationPlan:
    """Classify changed paths into selective multi-crate CI and local verification gates."""
    normalized = tuple(norm for item in changed_files if (norm := _normalize_path(item)))

    full_ci = (
        event_name in {"push", "schedule"}
        or (event_name == "workflow_dispatch" and input_full_matrix)
        or (event_name == "pull_request" and pr_has_full_ci_label)
    )
    use_full_matrix = (not repo_private and full_ci) or (
        event_name == "workflow_dispatch" and input_full_matrix
    )
    rust_os_matrix = FULL_RUST_OS_MATRIX if use_full_matrix else FAST_RUST_OS_MATRIX
    python_matrix = FULL_PYTHON_MATRIX if use_full_matrix else FAST_PYTHON_MATRIX

    if event_name in {"schedule", "workflow_dispatch"} or (event_name == "push" and not normalized):
        rust_crates = tuple(sorted(PURE_RUST_CRATES))
        return VerificationPlan(
            tier="L2",
            rust_quality=True,
            rust_test=True,
            rust_crates=rust_crates,
            rust_test_args=_format_rust_test_args(rust_crates),
            standalone_c_abi=True,
            standalone_wasm=True,
            clippy_targets=rust_crates,
            type_check=True,
            python_test=True,
            oracle_parity=True,
            regression_gate=True,
            free_threaded_test=True,
            docs_build=True,
            contrast_check=True,
            full_ci=full_ci,
            use_full_matrix=use_full_matrix,
            rust_os_matrix=rust_os_matrix,
            python_matrix=python_matrix,
            changed_files=normalized,
        )

    if event_name == "pull_request" and not normalized:
        rust_crates = tuple(sorted(PURE_RUST_CRATES))
        return VerificationPlan(
            tier="L2",
            rust_quality=True,
            rust_test=True,
            rust_crates=rust_crates,
            rust_test_args=_format_rust_test_args(rust_crates),
            standalone_c_abi=True,
            standalone_wasm=True,
            clippy_targets=rust_crates,
            type_check=True,
            python_test=True,
            oracle_parity=True,
            regression_gate=True,
            free_threaded_test=True,
            docs_build=True,
            contrast_check=True,
            full_ci=full_ci,
            use_full_matrix=use_full_matrix,
            rust_os_matrix=rust_os_matrix,
            python_matrix=python_matrix,
            changed_files=normalized,
        )

    pure_set: set[str] = set()
    clippy_set: set[str] = set()
    rust_quality = False
    rust_test = False
    standalone_c_abi = False
    standalone_wasm = False
    type_check = False
    python_test = False
    oracle_parity = False
    regression_gate = False
    free_threaded_test = False
    docs_build = event_name in {"push", "schedule", "workflow_dispatch"} or (
        event_name == "pull_request" and pr_has_full_ci_label
    )
    contrast_check = False
    has_non_doc = False

    def _enable_all() -> None:
        nonlocal rust_quality, rust_test, standalone_c_abi, standalone_wasm
        nonlocal type_check, python_test, oracle_parity, regression_gate, free_threaded_test
        nonlocal docs_build, contrast_check
        pure_set.update(PURE_RUST_CRATES)
        clippy_set.update(PURE_RUST_CRATES)
        rust_quality = True
        rust_test = True
        standalone_c_abi = True
        standalone_wasm = True
        type_check = True
        python_test = True
        oracle_parity = True
        regression_gate = True
        free_threaded_test = True
        docs_build = True
        contrast_check = True

    def _enable_python_suite() -> None:
        nonlocal type_check, python_test, oracle_parity, regression_gate, free_threaded_test
        type_check = True
        python_test = True
        oracle_parity = True
        regression_gate = True
        free_threaded_test = True

    for path in normalized:
        if _matches_any(path, DOCS_BUILD_GLOBS):
            docs_build = True
        if _matches_any(path, CONTRAST_CHECK_GLOBS):
            contrast_check = True
        if _matches_any(path, DOCS_ONLY_GLOBS):
            continue
        has_non_doc = True

        if _matches_any(path, GLOBAL_TRIGGER_GLOBS):
            _enable_all()
            continue

        if path.startswith("rust/"):
            parts = path.split("/", 2)
            crate = parts[1] if len(parts) > 1 else ""
            if crate in CRATE_DEPENDENTS:
                deps = CRATE_DEPENDENTS[crate]
                pure_deps = [c for c in deps if c in PURE_RUST_CRATES]
                pure_set.update(pure_deps)
                clippy_set.update(pure_deps if pure_deps else [crate])
                rust_quality = True
                if pure_set:
                    rust_test = True
                if STANDALONE_C_ABI_CRATE in deps:
                    standalone_c_abi = True
                    rust_test = True
                if STANDALONE_WASM_CRATE in deps:
                    standalone_wasm = True
                    rust_test = True
                if PYTHON_EXT_CRATE in deps:
                    _enable_python_suite()
                    if crate != PYTHON_EXT_CRATE:
                        # Type check stays on hygiene-check; keep explicit L2 signal lean for Rust-only edits.
                        type_check = False
            else:
                _enable_all()
            continue

        if path.startswith("fuzz/"):
            rust_quality = True
            continue

        if path.startswith(("src/", "tests/", "tools/", "benchmarks/", "testdata/", ".github/workflows/")):
            _enable_python_suite()
            continue

        _enable_all()

    if full_ci and has_non_doc:
        if rust_test or pr_has_full_ci_label:
            pure_set.update(PURE_RUST_CRATES)
            clippy_set.update(PURE_RUST_CRATES)
            standalone_c_abi = True
            standalone_wasm = True
        if pr_has_full_ci_label:
            _enable_all()

    rust_crates = tuple(sorted(pure_set))
    clippy_targets = tuple(sorted(clippy_set))
    rust_test_args = _format_rust_test_args(rust_crates)

    if not (
        rust_quality
        or rust_test
        or type_check
        or python_test
        or oracle_parity
        or regression_gate
        or free_threaded_test
    ):
        tier = "docs"
    elif rust_quality or rust_test:
        tier = "L2"
    else:
        tier = "L1"

    return VerificationPlan(
        tier=tier,
        rust_quality=rust_quality,
        rust_test=rust_test,
        rust_crates=rust_crates,
        rust_test_args=rust_test_args,
        standalone_c_abi=standalone_c_abi,
        standalone_wasm=standalone_wasm,
        clippy_targets=clippy_targets,
        type_check=type_check,
        python_test=python_test,
        oracle_parity=oracle_parity,
        regression_gate=regression_gate,
        free_threaded_test=free_threaded_test,
        docs_build=docs_build,
        contrast_check=contrast_check,
        full_ci=full_ci,
        use_full_matrix=use_full_matrix,
        rust_os_matrix=rust_os_matrix,
        python_matrix=python_matrix,
        changed_files=normalized,
    )


def _git_lines(root: pathlib.Path, args: list[str]) -> list[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def collect_ci_changed_files(
    root: pathlib.Path,
    *,
    event_name: str,
    base_ref: str,
    push_before: str,
    push_sha: str,
) -> list[str]:
    """Collect changed files for pull_request / push events in CI."""
    if event_name == "pull_request" and base_ref:
        return _git_lines(root, ["diff", "--name-only", f"origin/{base_ref}...HEAD"])
    if (
        event_name == "push"
        and push_before
        and push_before != "0" * 40
        and subprocess.run(
            ["git", "cat-file", "-e", f"{push_before}^{{commit}}"],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    ):
        target = push_sha or "HEAD"
        return _git_lines(root, ["diff", "--name-only", f"{push_before}..{target}"])
    return []


def collect_local_changed_files(root: pathlib.Path, base_ref: str) -> list[str]:
    """Collect committed diff vs base_ref plus unstaged/untracked local files."""
    files: set[str] = set()
    if (
        subprocess.run(
            ["git", "rev-parse", "--verify", base_ref],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    ):
        files.update(_git_lines(root, ["diff", "--name-only", f"{base_ref}...HEAD"]))
    files.update(_git_lines(root, ["diff", "--name-only"]))
    files.update(_git_lines(root, ["diff", "--cached", "--name-only"]))
    status_lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if status_lines.returncode == 0:
        entries = status_lines.stdout.split(b"\x00")
        idx = 0
        while idx < len(entries):
            raw = entries[idx].decode("utf-8", errors="ignore")
            idx += 1
            if len(raw) < 4:
                continue
            code = raw[:2]
            path = raw[3:]
            if path:
                files.add(path)
            if "R" in code or "C" in code:
                idx += 1
    return sorted(files)


def _pkg_flags(targets: Sequence[str]) -> list[str]:
    if not targets:
        return []
    if set(targets) == set(PURE_RUST_CRATES):
        return ["--workspace", "--exclude", PYTHON_EXT_CRATE]
    flags: list[str] = []
    for crate in sorted(targets):
        flags.extend(["-p", crate])
    return flags


def _git_ref_exists(root: pathlib.Path, ref: str) -> bool:
    if not ref:
        return False
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def _mypy_prefix(py_exe: str) -> list[str]:
    if importlib.util.find_spec("mypy") is not None:
        return [py_exe, "-B", "-m", "mypy"]
    return ["mypy"]


def build_hygiene_commands(
    *,
    base_ref: str | None = None,
    include_actionlint: bool = True,
    require_actionlint: bool = False,
    cpd_summary: pathlib.Path | None = None,
    root: pathlib.Path = REPO_ROOT,
) -> list[CommandSpec]:
    """Build the canonical CI & pre-commit hygiene gate commands."""
    py_exe = sys.executable
    mypy_cmd = _mypy_prefix(py_exe)
    specs: list[CommandSpec] = [
        CommandSpec(argv=("ruff", "check", "--no-cache", *RUFF_TARGETS)),
        CommandSpec(argv=("ruff", "format", "--check", "--no-cache", *RUFF_TARGETS)),
    ]
    for py_ver in MYPY_PYTHON_VERSIONS:
        specs.append(
            CommandSpec(
                argv=(
                    *mypy_cmd,
                    "--config-file",
                    "pyproject.toml",
                    "--python-version",
                    py_ver,
                    "--no-incremental",
                    "--cache-dir",
                    "/dev/null",
                    *MYPY_TARGETS,
                )
            )
        )

    if include_actionlint and (require_actionlint or shutil.which("actionlint") is not None):
        specs.append(CommandSpec(argv=("actionlint",)))

    guardrail_argv: list[str] = [
        py_exe,
        "-B",
        "tools/check_ci_guardrails.py",
        "--cpd",
        "--cpd-threshold",
        CPD_THRESHOLD,
        "--jscpd",
    ]
    if base_ref and _git_ref_exists(root, base_ref):
        guardrail_argv.extend(["--base-ref", base_ref])
    if cpd_summary is not None:
        guardrail_argv.extend(["--cpd-summary", str(cpd_summary)])
    specs.append(CommandSpec(argv=(py_exe, "-B", "tools/check_contrast.py")))
    specs.append(CommandSpec(argv=tuple(guardrail_argv)))
    return specs


def build_rust_quality_commands(
    *,
    use_ramdisk: bool = False,
    root: pathlib.Path = REPO_ROOT,
) -> list[CommandSpec]:
    """Build the canonical CI rust-quality gate commands."""
    prefix = ("./tools/with_ramdisk.sh",) if use_ramdisk and sys.platform == "darwin" else ()
    specs: list[CommandSpec] = [
        CommandSpec(argv=(*prefix, "cargo", "fmt", "--all", "--", "--check")),
        CommandSpec(
            argv=("cargo", "fmt", "--all", "--", "--check"),
            cwd=root / "rust" / "netcdf-c-abi",
        ),
        CommandSpec(
            argv=("cargo", "fmt", "--all", "--", "--check"),
            cwd=root / "rust" / "netcdf-wasm",
        ),
        CommandSpec(
            argv=("cargo", "fmt", "--all", "--", "--check"),
            cwd=root / "fuzz",
        ),
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "doc",
                "--workspace",
                "--exclude",
                PYTHON_EXT_CRATE,
                "--all-features",
                "--no-deps",
            ),
            env=(("RUSTDOCFLAGS", "-D warnings"),),
        ),
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "doc",
                "--manifest-path",
                "rust/netcdf-c-abi/Cargo.toml",
                "--all-features",
                "--no-deps",
            ),
            env=(("RUSTDOCFLAGS", "-D warnings"),),
        ),
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "doc",
                "--manifest-path",
                "rust/netcdf-wasm/Cargo.toml",
                "--all-features",
                "--no-deps",
            ),
            env=(("RUSTDOCFLAGS", "-D warnings"),),
        ),
    ]
    # 1-2. Workspace default & all features
    for feature_flags in ((), ("--all-features",)):
        specs.append(
            CommandSpec(
                argv=(
                    *prefix,
                    "cargo",
                    "clippy",
                    "--workspace",
                    *feature_flags,
                    "--all-targets",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER1_CLIPPY_FLAGS,
                )
            )
        )
        specs.append(
            CommandSpec(
                argv=(
                    *prefix,
                    "cargo",
                    "clippy",
                    "--workspace",
                    *feature_flags,
                    "--lib",
                    "--bins",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER2_CLIPPY_FLAGS,
                )
            )
        )
    # 3. Feature-bearing workspace crates with --no-default-features
    for crate in NO_DEFAULT_FEATURES_CRATES:
        specs.append(
            CommandSpec(
                argv=(
                    *prefix,
                    "cargo",
                    "clippy",
                    "-p",
                    crate,
                    "--no-default-features",
                    "--lib",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER2_CLIPPY_FLAGS,
                )
            )
        )
    # 4. Standalone rust/netcdf-c-abi (default, all-features, no-default-features)
    for feature_flags in ((), ("--all-features",)):
        specs.append(
            CommandSpec(
                argv=(
                    *prefix,
                    "cargo",
                    "clippy",
                    "--manifest-path",
                    "rust/netcdf-c-abi/Cargo.toml",
                    *feature_flags,
                    "--all-targets",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER1_CLIPPY_FLAGS,
                )
            )
        )
        specs.append(
            CommandSpec(
                argv=(
                    *prefix,
                    "cargo",
                    "clippy",
                    "--manifest-path",
                    "rust/netcdf-c-abi/Cargo.toml",
                    *feature_flags,
                    "--lib",
                    "--bins",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER2_CLIPPY_FLAGS,
                )
            )
        )
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "rust/netcdf-c-abi/Cargo.toml",
                "--no-default-features",
                "--lib",
                "--profile",
                "fast-test",
                "--",
                *TIER2_CLIPPY_FLAGS,
            )
        )
    )
    # 5. Standalone rust/netcdf-wasm (host + wasm32-unknown-unknown)
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "rust/netcdf-wasm/Cargo.toml",
                "--all-targets",
                "--profile",
                "fast-test",
                "--",
                *TIER1_CLIPPY_FLAGS,
            )
        )
    )
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "rust/netcdf-wasm/Cargo.toml",
                "--lib",
                "--profile",
                "fast-test",
                "--",
                *TIER2_CLIPPY_FLAGS,
            )
        )
    )
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "rust/netcdf-wasm/Cargo.toml",
                "--target",
                "wasm32-unknown-unknown",
                "--lib",
                "--",
                *TIER2_CLIPPY_FLAGS,
            )
        )
    )
    # 6. Standalone fuzz crate
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "fuzz/Cargo.toml",
                "--all-targets",
                "--",
                *TIER1_CLIPPY_FLAGS,
            )
        )
    )
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "clippy",
                "--manifest-path",
                "fuzz/Cargo.toml",
                "--bins",
                "--",
                *TIER2_CLIPPY_FLAGS,
            )
        )
    )
    # 7. wasm32-unknown-unknown target check
    specs.append(
        CommandSpec(
            argv=(
                *prefix,
                "cargo",
                "check",
                "--manifest-path",
                "rust/netcdf-wasm/Cargo.toml",
                "--target",
                "wasm32-unknown-unknown",
            )
        )
    )
    return specs


def build_local_commands(
    plan: VerificationPlan,
    *,
    base_ref: str,
    skip_rust: bool = False,
    use_ramdisk: bool = False,
    run_pytest: bool = True,
) -> list[list[str]]:
    """Build ordered local verification commands matching the computed plan tier."""
    commands: list[list[str]] = []
    py_exe = sys.executable
    mypy_cmd = _mypy_prefix(py_exe)

    if plan.type_check or plan.python_test:
        commands.append(["ruff", "check", "--no-cache", *RUFF_TARGETS])
        commands.append(["ruff", "format", "--check", "--no-cache", *RUFF_TARGETS])
        for py_ver in MYPY_PYTHON_VERSIONS:
            commands.append(
                [
                    *mypy_cmd,
                    "--config-file",
                    "pyproject.toml",
                    "--python-version",
                    py_ver,
                    "--no-incremental",
                    "--cache-dir",
                    "/dev/null",
                    *MYPY_TARGETS,
                ]
            )
        guardrail_cmd = [
            py_exe,
            "-B",
            "tools/check_ci_guardrails.py",
            "--cpd",
            "--cpd-threshold",
            CPD_THRESHOLD,
            "--jscpd",
        ]
        if _git_ref_exists(REPO_ROOT, base_ref):
            guardrail_cmd.extend(["--base-ref", base_ref])
        commands.append(guardrail_cmd)
        if run_pytest and plan.tier == "L1" and (REPO_ROOT / "tests" / "test_fast_verify.py").is_file():
            commands.append(
                [
                    py_exe,
                    "-B",
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-q",
                    "tests/test_fast_verify.py",
                ]
            )

    if plan.contrast_check:
        commands.append([py_exe, "-B", "tools/check_contrast.py"])

    if not skip_rust and (plan.rust_quality or plan.rust_test):
        prefix = ["./tools/with_ramdisk.sh"] if use_ramdisk and sys.platform == "darwin" else []
        clippy_flags = _pkg_flags(plan.clippy_targets)
        commands.append(prefix + ["cargo", "fmt", "--all", "--", "--check"])
        if clippy_flags:
            commands.append(
                prefix
                + [
                    "cargo",
                    "clippy",
                    *clippy_flags,
                    "--all-targets",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER1_CLIPPY_FLAGS,
                ]
            )
            commands.append(
                prefix
                + [
                    "cargo",
                    "clippy",
                    *clippy_flags,
                    "--lib",
                    "--bins",
                    "--profile",
                    "fast-test",
                    "--",
                    *TIER2_CLIPPY_FLAGS,
                ]
            )
        if plan.rust_crates:
            test_flags = _pkg_flags(plan.rust_crates)
            if shutil.which("cargo-nextest"):
                commands.append(
                    prefix + ["cargo", "nextest", "run", "--cargo-profile", "fast-test", *test_flags]
                )
            else:
                commands.append(prefix + ["cargo", "test", "--profile", "fast-test", *test_flags])
        if plan.standalone_c_abi:
            commands.append(
                prefix
                + [
                    "cargo",
                    "test",
                    "--manifest-path",
                    "rust/netcdf-c-abi/Cargo.toml",
                    "--profile",
                    "fast-test",
                ]
            )
        if plan.standalone_wasm:
            commands.append(
                prefix
                + [
                    "cargo",
                    "test",
                    "--manifest-path",
                    "rust/netcdf-wasm/Cargo.toml",
                    "--profile",
                    "fast-test",
                ]
            )

    return commands


def _run_command_specs(specs: Sequence[CommandSpec], base_env: dict[str, str]) -> int:
    for spec in specs:
        print(f"+ {spec.format_display()}", flush=True)
        cmd_env = base_env.copy()
        for key, value in spec.env:
            cmd_env[key] = value
        proc = subprocess.run(
            list(spec.argv),
            cwd=spec.cwd or REPO_ROOT,
            env=cmd_env,
            check=False,
        )
        if proc.returncode != 0:
            return proc.returncode
    return 0


def _write_github_outputs(path: pathlib.Path, outputs: dict[str, str]) -> None:
    lines: list[str] = []
    for key, value in outputs.items():
        if "\n" in value:
            raise ValueError(f"Unexpected newline in output {key!r}")
        lines.append(f"{key}={value}\n")
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CI planning and diff-aware local command routing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ci-plan",
        action="store_true",
        help="Emit CI routing plan (and optionally write --github-output).",
    )
    parser.add_argument(
        "--github-output",
        type=pathlib.Path,
        default=None,
        help="Path to $GITHUB_OUTPUT file for --ci-plan.",
    )
    parser.add_argument(
        "--base-ref",
        default="origin/main",
        help="Base git ref for local diff inspection (default: origin/main).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit changed files list (overrides git diff discovery).",
    )
    parser.add_argument(
        "--plan-only",
        "--dry-run",
        dest="plan_only",
        action="store_true",
        help="Print computed plan and commands without executing them.",
    )
    parser.add_argument(
        "--skip-rust",
        action="store_true",
        help="Skip Rust cargo steps in local execution mode.",
    )
    parser.add_argument(
        "--ramdisk",
        action="store_true",
        help="Wrap local cargo commands with tools/with_ramdisk.sh on macOS.",
    )
    parser.add_argument(
        "--hygiene",
        action="store_true",
        help="Run the canonical hygiene gate (Ruff, Mypy, actionlint, guardrails & CPD).",
    )
    parser.add_argument(
        "--rust-quality",
        action="store_true",
        help="Run the canonical Rust quality gate (rustfmt, rustdoc, Clippy matrix, wasm, fuzz).",
    )
    parser.add_argument(
        "--skip-actionlint",
        action="store_true",
        help="Skip actionlint inside --hygiene mode (e.g. when run by a dedicated hook).",
    )
    parser.add_argument(
        "--require-actionlint",
        action="store_true",
        help="Require actionlint inside --hygiene mode (used in CI).",
    )
    parser.add_argument(
        "--cpd-summary",
        type=pathlib.Path,
        default=None,
        help="Optional Markdown CPD summary output path for --hygiene mode.",
    )
    parser.add_argument(
        "--no-pytest",
        action="store_true",
        help="Skip local pytest invocation in L1 mode.",
    )
    args = parser.parse_args(argv)

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARGO_PROFILE_TEST_DEBUG"] = "0"
    env["CARGO_PROFILE_TEST_STRIP"] = "symbols"

    if args.hygiene or args.rust_quality:
        specs: list[CommandSpec] = []
        if args.hygiene:
            specs.extend(
                build_hygiene_commands(
                    base_ref=args.base_ref,
                    include_actionlint=not args.skip_actionlint,
                    require_actionlint=args.require_actionlint,
                    cpd_summary=args.cpd_summary,
                )
            )
        if args.rust_quality:
            specs.extend(build_rust_quality_commands(use_ramdisk=args.ramdisk))
        if args.plan_only:
            print(
                json.dumps(
                    {"commands": [spec.format_display() for spec in specs]},
                    indent=2,
                )
            )
            return 0
        return _run_command_specs(specs, env)

    if args.ci_plan:
        event_name = os.environ.get("EVENT_NAME", "pull_request")
        base_ref = os.environ.get("BASE_REF", "")
        push_before = os.environ.get("PUSH_BEFORE", "")
        push_sha = os.environ.get("PUSH_SHA", "")
        repo_private = _parse_bool(os.environ.get("REPO_PRIVATE"), default=False)
        input_full_matrix = _parse_bool(os.environ.get("INPUT_FULL_MATRIX"), default=True)
        pr_has_full_ci_label = _parse_bool(os.environ.get("PR_HAS_FULL_CI_LABEL"), default=False)
        changed = (
            list(args.files)
            if args.files is not None
            else collect_ci_changed_files(
                REPO_ROOT,
                event_name=event_name,
                base_ref=base_ref,
                push_before=push_before,
                push_sha=push_sha,
            )
        )
        plan = build_verification_plan(
            changed,
            event_name=event_name,
            repo_private=repo_private,
            input_full_matrix=input_full_matrix,
            pr_has_full_ci_label=pr_has_full_ci_label,
        )
        print(json.dumps(plan.to_dict(), indent=2))
        if args.github_output is not None:
            _write_github_outputs(args.github_output, plan.to_github_outputs())
        return 0

    changed = (
        list(args.files) if args.files is not None else collect_local_changed_files(REPO_ROOT, args.base_ref)
    )
    plan = build_verification_plan(
        changed,
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    commands = build_local_commands(
        plan,
        base_ref=args.base_ref,
        skip_rust=args.skip_rust,
        use_ramdisk=args.ramdisk,
        run_pytest=not args.no_pytest,
    )

    payload = {
        "plan": plan.to_dict(),
        "commands": [shlex.join(cmd) for cmd in commands],
    }
    print(json.dumps(payload, indent=2))

    if args.plan_only:
        return 0

    for cmd in commands:
        print(f"+ {shlex.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
