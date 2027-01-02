#!/usr/bin/env python3
"""Repository guardrails: privacy, lazy imports, dead_code/allow bans, test naming,
fuzz coverage, oversized-file advisory, PR-diff hygiene, and pure-Python CPD.

Everything except the oversized-file advisory and optional ``--jscpd`` check is a
hard gate. ``--cpd`` runs the built-in zero-dependency rolling-hash detector
across ``src/`` and ``rust/`` and enforces ``--cpd-threshold``.
"""

from __future__ import annotations

import argparse
import ast
from bisect import bisect_right
from collections import Counter
import concurrent.futures
from dataclasses import dataclass
import fnmatch
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import zlib

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
PRIVACY_PATTERNS: tuple[str, ...] = (
    "/" + "Users/",
    "/" + "Volumes/",
    "gdou" + "_sugon",
    "gdou" + "_GPU",
    "gdou" + "_liuclei",
    "qy" + "su",
    "/data" + "4/",
)
PRIVACY_REGEXES: tuple[re.Pattern[str], ...] = (re.compile(r"\b" + "comp" + r"ute\d+\b"),)
PRIVACY_ROOTS = ("rust", "src", "tests", "tools", "benchmarks", "fuzz", ".github", "docs")
BINARY_SUFFIXES = frozenset(
    {
        ".nc",
        ".h5",
        ".zst",
        ".mp4",
        ".gif",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".ico",
        ".woff2",
        ".so",
        ".pyd",
        ".dylib",
        ".dll",
    }
)

HEAVY_LAZY_MODULES = frozenset({"numpy", "xarray", "dask", "pandas"})
LAZY_ENTRY_MODULES = (
    "src/netcdfrust/__init__.py",
    "src/netcdfrust/cli.py",
    "src/netcdfx/__init__.py",
)

DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
ALLOW_SAFETY_CLIPPY_RE = re.compile(
    r"allow\([^)]*clippy::(?:"
    r"panic|panic_in_result_fn|unwrap_used|expect_used|undocumented_unsafe_blocks|"
    r"arithmetic_side_effects|indexing_slicing|cast_possible_truncation|"
    r"cast_sign_loss|cast_possible_wrap|checked_conversions|todo|unimplemented|"
    r"disallowed_methods"
    r")\b"
)

OVERSIZED_FILE_LINE_THRESHOLD = 3000

# Ban milestone/issue/wave/phase-N/stage-N/audit/batch/PR/bug/priority/regression-dump
# names while allowing legitimate HDF5 terms such as `phase_change` and
# `intermediate_stages`.
TEST_ISSUE_SUFFIX_RE = re.compile(r"^test_.*_[0-9]+\.(?:py|rs)$", re.IGNORECASE)
TEST_FILENAME_BAD_RE = re.compile(
    r"(?:^|[_-])(?:issues?|milestones?|audits?|waves?|regressions?)(?:[_.-]|\d|$)"
    r"|(?:^|[_-])batch(?:es|[_-]?\d+[a-z]?)?(?:[_.-]|$)"
    r"|(?:^|[_-])(?:phase|stage)[_-]?\d+[a-z]?(?:[_.-]|$)"
    r"|(?:^|[_-])(?:phase|stage)_(?:fix|cleanup|audit|refactor)(?:[_.-]|$)"
    r"|(?:^|[_-])(?:pr|bug)[_-]?\d+(?:[_.-]|$)"
    r"|(?:^|[_-])(?:p[0-2]|w\d+)(?:[_.-]|$)",
    re.IGNORECASE,
)
TEST_IDENT_BAD_RE = re.compile(
    r"(?:^|_)(?:issues?|milestones?|audits?|waves?|regressions?)(?:_|\d|$)"
    r"|(?:^|_)batch(?:es|[_-]?\d+[a-z]?)?(?:_|$)"
    r"|(?:^|_)(?:phase|stage)[_-]?\d+[a-z]?(?:_|$)"
    r"|(?:^|_)(?:phase|stage)_(?:fix|cleanup|audit|refactor)(?:_|$)"
    r"|(?:^|_)(?:pr|bug)[_-]?\d+(?:_|$)"
    r"|(?:^|_)(?:p[0-2]|w\d+)(?:_|$)",
    re.IGNORECASE,
)
PY_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(")
PY_TEST_CLASS_RE = re.compile(r"^\s*class\s+(Test[A-Za-z0-9_]+)\b")
RS_FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*[<(]")
RS_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z0-9_]+)\b")
RS_TEST_ATTR_RE = re.compile(r"^\s*#\[(?:[A-Za-z0-9_:]+\s*::\s*)?test(?:\(|\])")

FUZZ_TARGETS = (
    "fuzz_hdf5_open_and_read",
    "fuzz_netcdf_open_and_read",
    "fuzz_classic_cdf_parse",
    "fuzz_hdf5_filters",
    "fuzz_nc4_mutated_roundtrip",
)

CPD_SKIP_DIRS = {"tests", "target", "tools", "fuzz", "testdata", "extern", "archive"}
PYTHON_TOKEN_RE = re.compile(
    r"#[^\n]*"
    r"|(?:[rRbBfFuU]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|[+\-*/%&|^~<>!=]=?|//=?|\*\*=?|<<=?|>>=?|:=|->|[()\[\]{},.:;@]"
)
RUST_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r"|r#*\"[\s\S]*?\"#*"
    r"|b?\"(?:\\.|[^\"\\])*\""
    r"|'(?:\\.|[^'\\\s]|[^\s']+(?='))'"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?"
    r"|::|->|=>|\.\.=|\.\.|&&|\|\||<<=?|>>=?|[+\-*/%&|^!<>]=?|[()\[\]{},.;:?@#~$]"
)
ROLLING_BASE = 1_000_000_007
ROLLING_MASK = (1 << 64) - 1


def _iter_tracked_files(root: pathlib.Path, roots: tuple[str, ...]) -> list[pathlib.Path]:
    """Return tracked and non-ignored workspace files under roots via git ls-files."""
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *roots],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            paths = [root / item.decode("utf-8", errors="ignore") for item in out.split(b"\x00") if item]
            return sorted(p for p in paths if p.is_file())
        except (OSError, subprocess.CalledProcessError):
            pass
    found: list[pathlib.Path] = []
    for sub in roots:
        base = root / sub
        if base.exists():
            found.extend(p for p in base.rglob("*") if p.is_file())
    return sorted(found)


def scan_privacy(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, tool, fuzz, workflow, or doc files leak local/private strings."""
    errors: list[str] = []
    paths = _iter_tracked_files(root, PRIVACY_ROOTS)
    paths.extend(sorted(p for p in root.glob("*.md") if p.is_file()))
    paths.extend(sorted(p for p in root.glob("*.toml") if p.is_file()))
    seen: set[pathlib.Path] = set()
    for path in paths:
        if path in seen or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        seen.add(path)
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PRIVACY_PATTERNS:
                if pat in line:
                    if rel == "tools/with_ramdisk.sh" and pat == "/" + "Volumes/":
                        continue
                    errors.append(f"privacy leak [{pat}] at {rel}:{lineno}")
            for rx in PRIVACY_REGEXES:
                if rx.search(line):
                    errors.append(f"privacy leak [node name] at {rel}:{lineno}")
    return errors


def check_lazy_imports_source(source: str, label: str) -> list[str]:
    """Reject module-level imports of heavy optional libraries in entry modules."""
    errors: list[str] = []
    tree = ast.parse(source)
    for node in tree.body:
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules = [node.module]
        for mod in modules:
            if mod.split(".")[0] in HEAVY_LAZY_MODULES:
                errors.append(f"{label}:{node.lineno}: eager top-level import of {mod!r} (must be lazy)")
    return errors


def scan_lazy_imports(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for rel in LAZY_ENTRY_MODULES:
        path = root / rel
        if path.is_file():
            errors.extend(check_lazy_imports_source(path.read_text(encoding="utf-8"), rel))
    return errors


def scan_dead_code_allows(root: pathlib.Path) -> list[str]:
    """Reject #[allow(dead_code)] anywhere in non-test/production Rust files."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs":
            continue
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            code = line.split("//", 1)[0]
            if DEAD_CODE_RE.search(code):
                errors.append(f"#[allow(dead_code)] forbidden: {rel}:{lineno}: {line.strip()}")
    return errors


def check_test_filename(name: str) -> str | None:
    """Return an error message if a test filename uses banned dump/milestone naming."""
    if TEST_ISSUE_SUFFIX_RE.match(name):
        return f"issue-numbered test filename forbidden: {name}"
    if TEST_FILENAME_BAD_RE.search(name):
        return (
            f"milestone/issue/wave/batch/regression-dump test filename forbidden: {name} "
            "(name test files after the domain feature or contract)"
        )
    return None


def check_test_identifier(ident: str) -> str | None:
    """Return an error message if a test function/class/module name uses banned naming."""
    if TEST_IDENT_BAD_RE.search(ident):
        return (
            f"forbidden milestone/issue/wave/batch/regression token in test name {ident!r} "
            "(describe the domain behavior instead)"
        )
    return None


def scan_test_naming(root: pathlib.Path) -> list[str]:
    """Enforce domain-based naming on all Python and Rust test files and test items."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests", "rust")):
        rel_parts = path.relative_to(root).parts
        rel = path.relative_to(root).as_posix()
        is_py_test = rel_parts[0] == "tests" and path.suffix == ".py"
        is_rs_integ = rel_parts[0] == "rust" and "tests" in rel_parts and path.suffix == ".rs"
        is_rs_file = rel_parts[0] == "rust" and path.suffix == ".rs"

        if is_py_test or is_rs_integ:
            msg = check_test_filename(path.name)
            if msg:
                errors.append(f"{rel}: {msg}")

        if is_py_test:
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                m = PY_TEST_DEF_RE.match(line) or PY_TEST_CLASS_RE.match(line)
                if m:
                    err = check_test_identifier(m.group(1))
                    if err:
                        errors.append(f"{rel}:{lineno}: {err}")
        elif is_rs_file:
            saw_test_attr = False
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                stripped = line.strip()
                if RS_TEST_ATTR_RE.match(line):
                    saw_test_attr = True
                    continue
                if stripped.startswith("#[") or not stripped or stripped.startswith("//"):
                    continue
                m_fn = RS_FN_RE.match(line)
                if m_fn:
                    fn_name = m_fn.group(1)
                    if is_rs_integ or saw_test_attr or fn_name.startswith("test_"):
                        err = check_test_identifier(fn_name)
                        if err:
                            errors.append(f"{rel}:{lineno}: {err}")
                    saw_test_attr = False
                    continue
                m_mod = RS_MOD_RE.match(line)
                if m_mod:
                    mod_name = m_mod.group(1)
                    if is_rs_integ or mod_name.startswith("test_"):
                        err = check_test_identifier(mod_name)
                        if err:
                            errors.append(f"{rel}:{lineno}: {err}")
                    saw_test_attr = False
                    continue
                saw_test_attr = False
    return errors


def scan_fuzz_coverage(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    if "fuzz" not in cargo.get("workspace", {}).get("exclude", []):
        errors.append("root Cargo.toml must list 'fuzz' in [workspace].exclude")
    fuzz_manifest = root / "fuzz" / "Cargo.toml"
    if not fuzz_manifest.is_file():
        return errors + ["fuzz/Cargo.toml is missing"]
    manifest = tomllib.loads(fuzz_manifest.read_text(encoding="utf-8"))
    bins = {b["name"] for b in manifest.get("bin", [])}
    deps = manifest.get("dependencies", {})
    for dep in ("libfuzzer-sys", "hdf5-reader", "netcdf-reader", "netcdf-writer"):
        if dep not in deps:
            errors.append(f"fuzz/Cargo.toml is missing dependency {dep!r}")
    for target in FUZZ_TARGETS:
        src = root / "fuzz" / "fuzz_targets" / f"{target}.rs"
        if target not in bins:
            errors.append(f"fuzz/Cargo.toml has no [[bin]] for {target}")
        if not src.is_file():
            errors.append(f"missing fuzz target source {src.relative_to(root).as_posix()}")
            continue
        text = src.read_text(encoding="utf-8")
        if "fuzz_target!" not in text or not re.search(r"\bMAX_[A-Z_]+\b", text):
            errors.append(f"{target}: needs fuzz_target! and an explicit MAX_* size cap")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    if '"fuzz/**"' not in pyproject:
        errors.append("pyproject.toml [tool.maturin].exclude must contain 'fuzz/**'")
    return errors


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    if path_str != "tools/with_ramdisk.sh":
        for prefix in LOCAL_PATH_PREFIXES:
            if prefix in line:
                return f"local path leak in PR diff: {path_str}:{lineno}: {line.strip()}"
    for pat in PRIVACY_PATTERNS:
        if pat in line and not (path_str == "tools/with_ramdisk.sh" and pat == "/" + "Volumes/"):
            return f"privacy leak [{pat}] in PR diff: {path_str}:{lineno}"
    for rx in PRIVACY_REGEXES:
        if rx.search(line):
            return f"privacy leak [node name] in PR diff: {path_str}:{lineno}"
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        code = line.split("//", 1)[0]
        if DEAD_CODE_RE.search(code):
            return f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
        if ALLOW_SAFETY_CLIPPY_RE.search(code):
            return (
                "new bare #[allow(clippy::...)] safety suppression in PR diff (fix the site or use "
                f'#[expect(clippy::..., reason = "...")]): {path_str}:{lineno}: {line.strip()}'
            )
    return None


def scan_pr_diff(root: pathlib.Path, base_ref: str) -> list[str]:
    diff = subprocess.check_output(
        ["git", "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    errors: list[str] = []
    current: str | None = None
    line_num = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            current = raw[6:]
            continue
        if raw.startswith("+++ "):
            current = None
            continue
        m = hunk_re.match(raw)
        if m:
            line_num = int(m.group(1))
            continue
        if raw.startswith("+") and current is not None:
            err = check_diff_added_line(current, str(line_num), raw[1:])
            if err:
                errors.append(err)
            line_num += 1
    return errors


def check_oversized_file_growth(
    rel_path: str,
    base_lines: int,
    current_lines: int,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> str | None:
    """Return a non-blocking advisory when a PR grows a file past the LOC threshold."""
    if current_lines > threshold and current_lines > base_lines:
        return (
            f"oversized file grew beyond {threshold} lines: "
            f"{rel_path} ({base_lines} -> {current_lines} lines)"
        )
    return None


def collect_oversized_file_advisories(
    root: pathlib.Path,
    base_ref: str,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> list[str]:
    """Check modified Python/Rust implementation files in PR diff for >threshold growth."""
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return []
    advisories: list[str] = []
    for raw in diff.stdout.splitlines():
        rel = raw.strip()
        if not rel:
            continue
        if not (
            (rel.startswith("src/") and rel.endswith(".py"))
            or (rel.startswith("rust/") and rel.endswith(".rs"))
        ):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(cur_path.read_text(encoding="utf-8", errors="ignore").splitlines())
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        adv = check_oversized_file_growth(rel, base_lines, current_lines, threshold=threshold)
        if adv is not None:
            advisories.append(adv)
    return advisories


@dataclass(frozen=True)
class TokenizedFile:
    """Token stream and rolling-window digests for one source file."""

    rel_path: str
    lang: str
    line_count: int
    tokens: tuple[str, ...]
    lines: tuple[int, ...]
    window_hashes: tuple[int, ...]


@dataclass(frozen=True)
class CloneMatch:
    """One verified duplicated block pair exceeding line and token thresholds."""

    lang: str
    file_a: str
    start_a: int
    end_a: int
    file_b: str
    start_b: int
    end_b: int
    tok_start_b: int
    token_count: int


@dataclass(frozen=True)
class LangCpdSummary:
    """Per-language copy-paste duplication summary metrics."""

    label: str
    files: int
    lines: int
    tokens: int
    clones: int
    dup_lines: int
    dup_tokens: int

    @property
    def lines_pct(self) -> float:
        return 100.0 * self.dup_lines / max(self.lines, 1)

    @property
    def tokens_pct(self) -> float:
        return 100.0 * self.dup_tokens / max(self.tokens, 1)


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Rust and Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src", "rust")):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
        elif rel.parts[0] == "rust" and path.suffix == ".rs" and path.name != "tests.rs":
            targets.append((path, rel.as_posix(), "rust"))
    return targets


def _tokenize_and_hash_worker(task: tuple[str, str, str, int]) -> TokenizedFile:
    """Worker entrypoint: lex one source file and compute rolling W-token hashes."""
    abs_path, rel_path, lang, min_tokens = task
    text = pathlib.Path(abs_path).read_text(encoding="utf-8", errors="ignore")
    line_count = len(text.splitlines())
    pattern = PYTHON_TOKEN_RE if lang == "python" else RUST_TOKEN_RE

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in pattern.finditer(text):
        lexeme = match.group(0)
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF))

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = (
                (rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE + digests[idx]
            ) & ROLLING_MASK
            window_hashes.append(rolling)

    return TokenizedFile(
        rel_path=rel_path,
        lang=lang,
        line_count=line_count,
        tokens=tuple(toks),
        lines=tuple(tok_lines),
        window_hashes=tuple(window_hashes),
    )


def _tokenize_parallel(
    tasks: list[tuple[str, str, str, int]],
    workers: int,
    t0: float,
) -> list[TokenizedFile]:
    """Run file tokenization across worker processes with sequential fallback."""
    if workers <= 1 or len(tasks) < 4:
        return [_tokenize_and_hash_worker(t) for t in tasks]
    try:
        results: list[TokenizedFile | None] = [None] * len(tasks)
        step = max(1, len(tasks) // 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_tokenize_and_hash_worker, task): idx for idx, task in enumerate(tasks)
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                done_count += 1
                if done_count % step == 0 or done_count == len(tasks):
                    print(
                        f"[cpd]   tokenized {done_count}/{len(tasks)} files ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
        return [item for item in results if item is not None]
    except (OSError, PermissionError):
        return [_tokenize_and_hash_worker(t) for t in tasks]


def _find_language_clones(
    files: list[TokenizedFile],
    min_lines: int,
    min_tokens: int,
) -> list[CloneMatch]:
    """Find maximal verified clones among files of the same language."""
    index: dict[int, list[tuple[int, int]]] = {}
    for file_idx, tf in enumerate(files):
        for pos, hval in enumerate(tf.window_hashes):
            index.setdefault(hval, []).append((file_idx, pos))

    seen_spans: set[tuple[int, int, int, int, int]] = set()
    matches: list[CloneMatch] = []
    for postings in index.values():
        if len(postings) < 2 or len(postings) > 64:
            continue
        for i, (fa_idx, pa) in enumerate(postings):
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if pa_i > 0 and pb_i > 0 and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]:
                    continue
                if t_a.tokens[pa_i : pa_i + min_tokens] != t_b.tokens[pb_i : pb_i + min_tokens]:
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while length < max_len and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]:
                    length += 1
                span_key = (fa_i, pa_i, fb_i, pb_i, length)
                if span_key in seen_spans:
                    continue
                sa, ea = t_a.lines[pa_i], t_a.lines[pa_i + length - 1]
                sb, eb = t_b.lines[pb_i], t_b.lines[pb_i + length - 1]
                if (ea - sa + 1) < min_lines or (eb - sb + 1) < min_lines:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    CloneMatch(
                        lang=t_a.lang,
                        file_a=t_a.rel_path,
                        start_a=sa,
                        end_a=ea,
                        file_b=t_b.rel_path,
                        start_b=sb,
                        end_b=eb,
                        tok_start_b=pb_i,
                        token_count=length,
                    )
                )
    return matches


def _count_duplication_coverage(
    matches: list[CloneMatch],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Count duplicated lines and tokens by marking each N-1 duplicate span."""
    covered_lines: dict[str, set[int]] = {}
    covered_tokens: dict[str, set[int]] = {}
    for m in matches:
        covered_lines.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
        covered_tokens.setdefault(m.file_b, set()).update(range(m.tok_start_b, m.tok_start_b + m.token_count))
    return covered_lines, covered_tokens


def _format_cpd_console_table(
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
) -> list[str]:
    """Render a 7-column Unicode summary table."""
    headers = (
        "Format",
        "Files analyzed",
        "Total lines",
        "Total tokens",
        "Clones found",
        "Duplicated lines",
        "Duplicated tokens",
    )
    table_rows = [
        (
            r.label,
            str(r.files),
            str(r.lines),
            str(r.tokens),
            str(r.clones),
            f"{r.dup_lines} ({r.lines_pct:.2f}%)",
            f"{r.dup_tokens} ({r.tokens_pct:.2f}%)",
        )
        for r in (*rows, total)
    ]
    widths = [max(len(headers[c]), *(len(row[c]) for row in table_rows)) for c in range(7)]

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _fmt(row: tuple[str, ...]) -> str:
        return "│" + "│".join(f" {row[c].ljust(widths[c])} " for c in range(7)) + "│"

    sep = _rule("├", "┼", "┤")
    out = [_rule("┌", "┬", "┐"), _fmt(headers)]
    for r in table_rows:
        out.append(sep)
        out.append(_fmt(r))
    out.append(_rule("└", "┴", "┘"))
    return out


def _write_cpd_markdown_summary(
    summary_path: str,
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
    top_matches: list[CloneMatch],
    *,
    total_clones: int,
    threshold: float,
    elapsed: float,
) -> None:
    """Append a Markdown summary table and structured duplicate report to GITHUB_STEP_SUMMARY."""
    status = "PASS" if total.lines_pct <= threshold else "FAIL"
    lines = [
        f"### Copy-Paste Duplication Guard ({status}: {total.lines_pct:.2f}% <= {threshold:.2f}% in {elapsed:.3f}s)",
        "",
        "| Format | Files analyzed | Total lines | Total tokens | Clones found | Duplicated lines | Duplicated tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in (*rows, total):
        name = f"**{r.label}**" if r is total else r.label
        lines.append(
            f"| {name} | {r.files} | {r.lines} | {r.tokens} | {r.clones} "
            f"| {r.dup_lines} ({r.lines_pct:.2f}%) | {r.dup_tokens} ({r.tokens_pct:.2f}%) |"
        )
    if top_matches:
        lines.extend(
            [
                "",
                f"<details><summary>Duplicate clone report (top {len(top_matches)} of {total_clones})</summary>",
                "",
                "| # | Format | Lines | Tokens | Location A | Location B |",
                "| ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for idx, m in enumerate(top_matches, 1):
            span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
            lines.append(
                f"| {idx} | {m.lang} | {span_lines} | {m.token_count} "
                f"| `{m.file_a}:{m.start_a}-{m.end_a}` | `{m.file_b}:{m.start_b}-{m.end_b}` |"
            )
        lines.extend(["", "</details>", ""])
    with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 2.0,
    workers: int | None = None,
    summary_path: str | None = None,
) -> tuple[bool, list[str]]:
    """Run multiprocess rolling-hash copy-paste detection across src/ and rust/."""
    t0 = time.perf_counter()
    targets = _collect_cpd_targets(root)
    py_count = sum(1 for _, _, lang in targets if lang == "python")
    rs_count = sum(1 for _, _, lang in targets if lang == "rust")
    n_workers = workers if workers and workers > 0 else min(os.cpu_count() or 2, 8)
    print(
        f"[cpd] Stage 1/3: tokenizing {len(targets)} files "
        f"({py_count} python, {rs_count} rust) with {n_workers} worker(s)...",
        flush=True,
    )

    tasks = [(str(path), rel, lang, min_tokens) for path, rel, lang in targets]
    tokenized = _tokenize_parallel(tasks, n_workers, t0)

    print(
        f"[cpd] Stage 2/3: matching {min_tokens}-token windows (min {min_lines} lines)...",
        flush=True,
    )
    by_lang: dict[str, list[TokenizedFile]] = {"python": [], "rust": []}
    for tf in tokenized:
        by_lang.setdefault(tf.lang, []).append(tf)

    all_matches: list[CloneMatch] = []
    rows: list[LangCpdSummary] = []
    for lang in ("python", "rust"):
        group = by_lang.get(lang, [])
        matches = _find_language_clones(group, min_lines=min_lines, min_tokens=min_tokens)
        cov_lines, cov_tokens = _count_duplication_coverage(matches)
        rows.append(
            LangCpdSummary(
                label=lang,
                files=len(group),
                lines=sum(tf.line_count for tf in group),
                tokens=sum(len(tf.tokens) for tf in group),
                clones=len(matches),
                dup_lines=sum(len(s) for s in cov_lines.values()),
                dup_tokens=sum(len(s) for s in cov_tokens.values()),
            )
        )
        all_matches.extend(matches)

    total = LangCpdSummary(
        label="Total:",
        files=sum(r.files for r in rows),
        lines=sum(r.lines for r in rows),
        tokens=sum(r.tokens for r in rows),
        clones=sum(r.clones for r in rows),
        dup_lines=sum(r.dup_lines for r in rows),
        dup_tokens=sum(r.dup_tokens for r in rows),
    )
    elapsed = time.perf_counter() - t0
    sorted_matches = sorted(all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a))
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(
        f"[cpd] Stage 3/3: clone report (showing top {len(console_clones)} of {total.clones}):",
        flush=True,
    )
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] ({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if total.clones > len(console_clones):
        print(
            f"... ({total.clones - len(console_clones)} additional smaller clones omitted)",
            flush=True,
        )

    for table_line in _format_cpd_console_table(rows, total):
        print(table_line, flush=True)
    print(f"Found {total.clones} clones.", flush=True)
    print(
        f"Detection time:: {elapsed:.3f}s (threshold <= {threshold:.2f}%)",
        flush=True,
    )

    if summary_path:
        _write_cpd_markdown_summary(
            summary_path,
            rows,
            total,
            summary_clones,
            total_clones=total.clones,
            threshold=threshold,
            elapsed=elapsed,
        )

    if total.lines_pct > threshold:
        return False, [
            f"CPD duplication {total.lines_pct:.2f}% exceeds threshold {threshold:.2f}% "
            f"({total.dup_lines}/{total.lines} lines across {total.clones} clones)"
        ]
    return True, []


def run_jscpd_advisory(root: pathlib.Path, threshold: float, summary: str | None) -> None:
    """Optional advisory duplicate-code report via jscpd; never fails when missing."""
    runner = shutil.which("jscpd")
    if runner:
        cmd = [runner]
    elif shutil.which("npx"):
        cmd = ["npx", "--yes", "jscpd"]
    else:
        print("ADVISORY: node/jscpd not available; skipping jscpd report")
        return
    out_dir = pathlib.Path(os.environ.get("TMPDIR", ".")) / "jscpd-report"
    cmd += [
        "rust",
        "src",
        "--format",
        "rust,python",
        "--ignore",
        "**/tests.rs,**/tests/**,**/target/**,**/fuzz/**",
        "--max-lines",
        "100000",
        "--max-size",
        "10mb",
        "--min-lines",
        "30",
        "--min-tokens",
        "120",
        "--reporters",
        "json",
        "--output",
        str(out_dir),
        "--silent",
    ]
    try:
        subprocess.run(cmd, cwd=root, check=False, timeout=600)
        report = json.loads((out_dir / "jscpd-report.json").read_text(encoding="utf-8"))
        pct = report["statistics"]["total"]["percentage"]
        line = f"ADVISORY: jscpd duplication {pct:.2f}% (target <= {threshold:.1f}%)"
        print(line)
        if summary:
            with pathlib.Path(summary).open("a", encoding="utf-8") as fh:
                fh.write(f"\n{line}\n")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"ADVISORY: jscpd skipped ({type(exc).__name__}: {exc})")
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


WORKFLOW_USES_RE = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)")
FULL_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}\b")
LATEST_TAG_RE = re.compile(r"(?<!:):latest(?![A-Za-z0-9_.-])")
UNVERIFIED_PIPE_SH_RE = re.compile(
    r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:env\s+)?(?:ba)?sh\b|https?://sh\.rustup\.rs\b"
)
GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b(?P<args>.*)")
UBUNTU_LATEST_RE = re.compile(r"\bubuntu-latest\b")
DOCKER_PULL_RE = re.compile(r"\bdocker\s+pull\b")
DOCKER_PULL_GUARDED_RE = re.compile(r"\b(?:if|until)\b.*\bdocker\s+pull\b|\bdocker\s+pull\b.*(?:&&|\|\|)")
SHELL_LOOP_START_RE = re.compile(r"^\s*(?:for|while|until)\b")
SHELL_LOOP_DONE_RE = re.compile(r"^\s*done\b")
SHELL_SLEEP_RE = re.compile(r"\bsleep\b")
PR_LABEL_GUARD_RE = re.compile(r"\bgithub\.event\.pull_request\.labels\b")
YAML_KEY_RE = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z0-9_-]+):(?P<rest>.*)$")
LABELED_WORD_RE = re.compile(r"\blabeled\b")


def _is_retried_docker_pull(lines: list[str], pull_idx: int) -> bool:
    """Return True if the docker pull at pull_idx is guarded inside a retry loop with sleep."""
    raw_line = lines[pull_idx]
    code_part = raw_line.split("#", 1)[0]
    if not DOCKER_PULL_GUARDED_RE.search(code_part):
        return False
    pull_indent = len(raw_line) - len(raw_line.lstrip(" "))

    loop_start: int | None = None
    loop_indent: int | None = None
    if SHELL_LOOP_START_RE.match(code_part):
        loop_start = pull_idx
        loop_indent = pull_indent
    else:
        for idx in range(pull_idx - 1, max(-1, pull_idx - 25), -1):
            candidate = lines[idx]
            stripped = candidate.lstrip(" ")
            if not stripped or stripped.startswith("#"):
                continue
            cand_code = candidate.split("#", 1)[0]
            cand_indent = len(candidate) - len(stripped)
            if cand_indent <= pull_indent and SHELL_LOOP_DONE_RE.match(cand_code):
                break
            if cand_indent < pull_indent and SHELL_LOOP_START_RE.match(cand_code):
                loop_start = idx
                loop_indent = cand_indent
                break
            if cand_indent < pull_indent and (stripped.startswith("- ") or stripped.startswith("run:")):
                break

    if loop_start is None or loop_indent is None:
        return False

    done_idx: int | None = None
    for idx in range(pull_idx + 1, min(len(lines), pull_idx + 25)):
        candidate = lines[idx]
        stripped = candidate.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        cand_code = candidate.split("#", 1)[0]
        cand_indent = len(candidate) - len(stripped)
        if cand_indent == loop_indent and SHELL_LOOP_DONE_RE.match(cand_code):
            done_idx = idx
            break
        if cand_indent < loop_indent:
            break

    if done_idx is None:
        return False

    return any(
        SHELL_SLEEP_RE.search(lines[idx].split("#", 1)[0])
        for idx in range(loop_start, done_idx + 1)
        if not lines[idx].lstrip().startswith("#")
    )


def _check_workflow_job_timeouts(lines: list[str], label: str) -> list[str]:
    """Return errors for any job under top-level 'jobs:' that omits job-level 'timeout-minutes'."""
    errors: list[str] = []
    in_jobs = False
    job_indent: int | None = None
    current_job: str | None = None
    current_job_lineno = 0
    prop_indent: int | None = None
    has_timeout = False
    is_reusable_call = False

    def _finalize_job() -> None:
        if current_job is not None and not has_timeout and not is_reusable_call:
            errors.append(f"{label}:{current_job_lineno}: job {current_job!r} must declare 'timeout-minutes'")

    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        indent = len(raw_line) - len(stripped)

        if not in_jobs:
            if indent == 0 and re.match(r"^jobs:\s*$", code_part):
                in_jobs = True
            continue

        if indent == 0:
            _finalize_job()
            in_jobs = False
            current_job = None
            break

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            _finalize_job()
            m = YAML_KEY_RE.match(code_part)
            if m:
                current_job = m.group("key")
                current_job_lineno = lineno
                prop_indent = None
                has_timeout = False
                is_reusable_call = False
            else:
                current_job = None
            continue

        if current_job is not None and indent > job_indent:
            if prop_indent is None:
                prop_indent = indent
            if indent == prop_indent:
                m = YAML_KEY_RE.match(code_part)
                if m:
                    key = m.group("key")
                    rest = m.group("rest").strip()
                    if key == "timeout-minutes" and rest:
                        has_timeout = True
                    elif key == "uses" and rest:
                        is_reusable_call = True

    if in_jobs:
        _finalize_job()
    return errors


def _check_workflow_pr_labeled_trigger(lines: list[str], label: str) -> list[str]:
    """Require 'labeled' in on.pull_request.types when a workflow checks PR labels."""
    first_guard_lineno: int | None = None
    for lineno, raw_line in enumerate(lines, 1):
        if raw_line.lstrip().startswith("#"):
            continue
        if PR_LABEL_GUARD_RE.search(raw_line.split("#", 1)[0]):
            first_guard_lineno = lineno
            break
    if first_guard_lineno is None:
        return []

    in_on = False
    on_child_indent: int | None = None
    pr_lineno: int | None = None
    pr_indent: int | None = None
    in_pr = False
    in_types = False
    types_indent: int | None = None
    has_labeled = False

    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        indent = len(raw_line) - len(stripped)

        if not in_on:
            if indent == 0 and re.match(r"^['\"]?on['\"]?:\s*$", code_part):
                in_on = True
            continue

        if indent == 0:
            break

        if on_child_indent is None:
            on_child_indent = indent

        if in_types and types_indent is not None:
            if indent > types_indent:
                if re.match(r"^-\s*['\"]?labeled['\"]?\s*$", stripped.split("#", 1)[0]):
                    has_labeled = True
                continue
            in_types = False

        if in_pr and pr_indent is not None:
            if indent <= pr_indent:
                in_pr = False
            else:
                m = YAML_KEY_RE.match(code_part)
                if m and m.group("key") == "types":
                    rest = m.group("rest").strip()
                    if rest:
                        if LABELED_WORD_RE.search(rest):
                            has_labeled = True
                    else:
                        in_types = True
                        types_indent = indent
                continue

        if indent == on_child_indent:
            m = YAML_KEY_RE.match(code_part)
            if m and m.group("key") == "pull_request":
                pr_lineno = lineno
                pr_indent = indent
                in_pr = True

    if has_labeled:
        return []

    report_lineno = pr_lineno if pr_lineno is not None else first_guard_lineno
    return [
        f"{label}:{report_lineno}: workflow checks github.event.pull_request.labels "
        "but 'on.pull_request.types' omits 'labeled'"
    ]


def check_workflow_pinning_source(source: str, label: str) -> list[str]:
    """Reject unpinned GitHub Actions, :latest container tags, unverified downloads, and workflow drift."""
    errors: list[str] = []
    lines = source.splitlines()
    non_comment_lines = [line.split("#", 1)[0] for line in lines if not line.lstrip().startswith("#")]
    has_sha256_check = any("sha256sum" in line for line in non_comment_lines)
    for lineno, raw_line in enumerate(lines, 1):
        if raw_line.lstrip().startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        uses_match = WORKFLOW_USES_RE.match(raw_line)
        if uses_match:
            ref = uses_match.group(1).strip("\"'")
            if ref.startswith("./"):
                continue
            if ref.startswith("docker://"):
                if LATEST_TAG_RE.search(ref) or not IMAGE_DIGEST_RE.search(ref):
                    errors.append(f"{label}:{lineno}: docker action {ref!r} must be pinned by @sha256 digest")
                continue
            if "@" not in ref or not FULL_COMMIT_SHA_RE.fullmatch(ref.rsplit("@", 1)[1]):
                errors.append(
                    f"{label}:{lineno}: unpinned GitHub Action {ref!r} — "
                    "pin to a 40-character commit SHA with a trailing version comment"
                )
        if LATEST_TAG_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: mutable ':latest' container tag is forbidden — "
                "pin an explicit tag and @sha256 digest"
            )
        if UNVERIFIED_PIPE_SH_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: unverified remote script execution is forbidden — "
                "download a version-pinned binary and verify its SHA256 checksum"
            )
        gh_match = GH_RELEASE_DOWNLOAD_RE.search(code_part)
        if gh_match:
            args = gh_match.group("args").strip()
            if not args or args.startswith("-"):
                errors.append(f"{label}:{lineno}: 'gh release download' must pin an explicit release tag")
            if not has_sha256_check:
                errors.append(
                    f"{label}:{lineno}: 'gh release download' must verify downloaded artifacts with sha256sum"
                )
        if UBUNTU_LATEST_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: floating 'ubuntu-latest' runner is forbidden — "
                "pin an explicit version such as 'ubuntu-24.04'"
            )
        if DOCKER_PULL_RE.search(code_part) and not _is_retried_docker_pull(lines, lineno - 1):
            errors.append(
                f"{label}:{lineno}: bare 'docker pull' must be wrapped in a retry loop with backoff"
            )
    errors.extend(_check_workflow_job_timeouts(lines, label))
    errors.extend(_check_workflow_pr_labeled_trigger(lines, label))
    return errors


def scan_workflow_pinning(root: pathlib.Path) -> list[str]:
    """Fail if GitHub Actions workflows use floating refs, :latest images, or unverified downloads."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.suffix not in {".yml", ".yaml"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(check_workflow_pinning_source(text, rel))
    return errors


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a GitHub Actions path glob pattern (supporting **, *, ?) to a regex."""
    parts: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        if pattern[i : i + 3] == "**/":
            parts.append("(?:.*/)?")
            i += 3
        elif pattern[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _parse_workspace_excludes(cargo_text: str) -> list[str]:
    """Extract normalized [workspace].exclude entries from root Cargo.toml text."""
    cargo = tomllib.loads(cargo_text)
    raw = cargo.get("workspace", {}).get("exclude", [])
    if not isinstance(raw, list):
        return []
    return [item.strip().strip("/") for item in raw if isinstance(item, str) and item.strip()]


def _extract_security_workflow_coverage(source: str) -> tuple[dict[str, list[str]], str]:
    """Extract on.{push,pull_request}.paths globs and non-comment jobs text from security.yml."""
    trigger_paths: dict[str, list[str]] = {"push": [], "pull_request": []}
    in_on = False
    current_event: str | None = None
    in_paths = False
    paths_indent = 0
    in_jobs = False
    jobs_lines: list[str] = []

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            in_on = stripped == "on:"
            current_event = None
            in_paths = False
            if stripped == "jobs:":
                in_jobs = True
            elif in_jobs and stripped.endswith(":"):
                in_jobs = False
            continue
        if in_jobs:
            jobs_lines.append(raw_line)
            continue
        if not in_on:
            continue
        if indent == 2 and stripped in {"push:", "pull_request:"}:
            current_event = stripped[:-1]
            in_paths = False
            continue
        if indent == 2:
            current_event = None
            in_paths = False
            continue
        if current_event is not None:
            if stripped == "paths:":
                in_paths = True
                paths_indent = indent
                continue
            if in_paths:
                if indent <= paths_indent:
                    in_paths = False
                elif stripped.startswith("- "):
                    val = stripped[2:].split("#", 1)[0].strip().strip("\"'")
                    if val:
                        trigger_paths[current_event].append(val)
    return trigger_paths, "\n".join(jobs_lines)


def _extract_dependabot_cargo_dirs(source: str) -> set[str]:
    """Extract normalized directories configured for package-ecosystem: cargo in dependabot.yml."""
    cargo_dirs: set[str] = set()
    in_updates = False
    item_indent: int | None = None
    cur_ecosystem: str | None = None
    cur_dirs: list[str] = []
    in_dirs_list = False
    dirs_indent = 0

    def _flush() -> None:
        if cur_ecosystem == "cargo":
            for d in cur_dirs:
                cargo_dirs.add(d.strip().strip("/"))

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            if in_updates:
                _flush()
                cur_ecosystem = None
                cur_dirs = []
                in_dirs_list = False
            in_updates = stripped == "updates:"
            item_indent = None
            continue
        if not in_updates:
            continue
        if stripped.startswith("- ") and (item_indent is None or indent == item_indent):
            _flush()
            item_indent = indent
            cur_ecosystem = None
            cur_dirs = []
            in_dirs_list = False
            entry_rest = stripped[2:].strip()
            if ":" in entry_rest:
                key, val = entry_rest.split(":", 1)
                key = key.strip()
                val = val.split("#", 1)[0].strip().strip("\"'")
                if key == "package-ecosystem":
                    cur_ecosystem = val
                elif key == "directory" and val:
                    cur_dirs.append(val)
            continue
        if in_dirs_list:
            if indent <= dirs_indent:
                in_dirs_list = False
            elif stripped.startswith("- "):
                val = stripped[2:].split("#", 1)[0].strip().strip("\"'")
                if val:
                    cur_dirs.append(val)
                continue
        if item_indent is not None and indent == item_indent + 2 and ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val_clean = val.split("#", 1)[0].strip().strip("\"'")
            if key == "package-ecosystem":
                cur_ecosystem = val_clean
            elif key == "directory" and val_clean:
                cur_dirs.append(val_clean)
            elif key == "directories":
                in_dirs_list = True
                dirs_indent = indent
    _flush()
    return cargo_dirs


def scan_standalone_manifest_coverage(root: pathlib.Path) -> list[str]:
    """Fail if any [workspace].exclude directory with a Cargo.toml lacks security.yml or dependabot.yml coverage."""
    cargo_toml = root / "Cargo.toml"
    if not cargo_toml.is_file():
        return []
    excluded_dirs = _parse_workspace_excludes(cargo_toml.read_text(encoding="utf-8"))
    standalone_dirs = [d for d in excluded_dirs if (root / d / "Cargo.toml").is_file()]
    if not standalone_dirs:
        return []

    errors: list[str] = []
    security_path = root / ".github" / "workflows" / "security.yml"
    if not security_path.is_file():
        for d in standalone_dirs:
            errors.append(
                f"standalone crate '{d}/Cargo.toml' is excluded in Cargo.toml but "
                ".github/workflows/security.yml is missing"
            )
    else:
        trigger_paths, jobs_body = _extract_security_workflow_coverage(
            security_path.read_text(encoding="utf-8")
        )
        for d in standalone_dirs:
            manifest_rel = f"{d}/Cargo.toml"
            for event in ("push", "pull_request"):
                patterns = trigger_paths[event]
                if patterns and not any(_glob_to_regex(pat).match(manifest_rel) for pat in patterns):
                    errors.append(
                        f"standalone crate '{manifest_rel}' is not matched by on.{event}.paths in "
                        ".github/workflows/security.yml — add it to the workflow path filters"
                    )
            if manifest_rel not in jobs_body:
                errors.append(
                    f"standalone crate '{manifest_rel}' is excluded in Cargo.toml but not audited in "
                    ".github/workflows/security.yml — add cargo audit and cargo deny steps for it"
                )

    dependabot_path = root / ".github" / "dependabot.yml"
    if not dependabot_path.is_file():
        for d in standalone_dirs:
            errors.append(
                f"standalone crate '/{d}' is excluded in Cargo.toml but .github/dependabot.yml is missing"
            )
    else:
        cargo_dirs = _extract_dependabot_cargo_dirs(dependabot_path.read_text(encoding="utf-8"))
        for d in standalone_dirs:
            if d not in cargo_dirs:
                errors.append(
                    f"standalone crate '/{d}' is excluded in Cargo.toml but missing a cargo entry in "
                    f'.github/dependabot.yml — add package-ecosystem: "cargo" with directory: "/{d}"'
                )
    return errors


EXTERNAL_ORACLE_REQUIRED_SAMPLE_PATHS: tuple[str, ...] = (
    "Cargo.toml",
    "Cargo.lock",
    "rust/hdf5-core/src/lib.rs",
    "rust/hdf5-reader/src/lib.rs",
    "rust/hdf5-writer/src/lib.rs",
    "rust/io-guard/src/lib.rs",
    "rust/netcdf-core/src/lib.rs",
    "rust/netcdf-reader/src/lib.rs",
    "rust/netcdf-writer/src/lib.rs",
)
EXTERNAL_VALIDATION_ID_RE = re.compile(r"^\s*id:\s*external-validation\b", re.MULTILINE)
VALIDATION_OUTCOME_ENV_RE = re.compile(
    r"VALIDATION_OUTCOME:\s*\$\{\{\s*steps\.external-validation\.outcome\s*\}\}"
)
VALIDATION_OUTCOME_SUCCESS_RE = re.compile(r"""VALIDATION_OUTCOME[^\n]*=\s*["']?success["']?""")


def _extract_workflow_triggers(source: str) -> tuple[dict[str, dict[str, list[str]]], str]:
    """Extract on.{push,pull_request} branches/paths and non-comment jobs text from a workflow."""
    events: dict[str, dict[str, list[str]]] = {}
    in_on = False
    current_event: str | None = None
    current_list_key: str | None = None
    list_indent = 0
    in_jobs = False
    jobs_lines: list[str] = []

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            in_on = stripped == "on:"
            current_event = None
            current_list_key = None
            if stripped == "jobs:":
                in_jobs = True
            elif in_jobs and stripped.endswith(":"):
                in_jobs = False
            continue
        if in_jobs:
            jobs_lines.append(raw_line)
            continue
        if not in_on:
            continue
        if indent == 2 and stripped in {"push:", "pull_request:"}:
            current_event = stripped[:-1]
            events.setdefault(current_event, {"branches": [], "paths": []})
            current_list_key = None
            continue
        if indent == 2:
            current_event = None
            current_list_key = None
            continue
        if current_event is not None:
            if current_list_key is not None and indent <= list_indent:
                current_list_key = None
            if stripped in {"paths:", "branches:"}:
                current_list_key = stripped[:-1]
                list_indent = indent
                continue
            if stripped.startswith("branches:"):
                rhs = stripped.split(":", 1)[1].split("#", 1)[0].strip()
                if rhs.startswith("[") and rhs.endswith("]"):
                    for item in rhs[1:-1].split(","):
                        val = item.strip().strip("\"'")
                        if val:
                            events[current_event]["branches"].append(val)
                elif rhs:
                    events[current_event]["branches"].append(rhs.strip("\"'"))
                continue
            if current_list_key is not None and stripped.startswith("- "):
                val = stripped[2:].split("#", 1)[0].strip().strip("\"'")
                if val:
                    events[current_event][current_list_key].append(val)
    return events, "\n".join(jobs_lines)


def scan_external_oracle_workflow(root: pathlib.Path) -> list[str]:
    """Verify external-oracle.yml triggers on main pushes, covers writer deps, and fails closed."""
    wf_path = root / ".github" / "workflows" / "external-oracle.yml"
    if not wf_path.is_file():
        return [".github/workflows/external-oracle.yml is missing"]

    source = wf_path.read_text(encoding="utf-8")
    events, jobs_body = _extract_workflow_triggers(source)
    errors: list[str] = []

    if "push" not in events:
        errors.append(".github/workflows/external-oracle.yml is missing an on.push trigger for main")
    elif "main" not in events["push"]["branches"]:
        errors.append(".github/workflows/external-oracle.yml on.push trigger must include branch 'main'")

    if "pull_request" not in events:
        errors.append(".github/workflows/external-oracle.yml is missing an on.pull_request trigger")

    for event in ("push", "pull_request"):
        if event not in events:
            continue
        patterns = events[event]["paths"]
        if patterns:
            for sample in EXTERNAL_ORACLE_REQUIRED_SAMPLE_PATHS:
                if not any(_glob_to_regex(pat).match(sample) for pat in patterns):
                    errors.append(
                        f".github/workflows/external-oracle.yml on.{event}.paths does not match '{sample}'"
                    )

    if not EXTERNAL_VALIDATION_ID_RE.search(jobs_body):
        errors.append(
            ".github/workflows/external-oracle.yml external validation step must define 'id: external-validation'"
        )
    if not VALIDATION_OUTCOME_ENV_RE.search(jobs_body):
        errors.append(
            ".github/workflows/external-oracle.yml archival hygiene step must pass "
            "VALIDATION_OUTCOME from steps.external-validation.outcome"
        )

    export_guard_lines: list[str] = []
    in_export_guard = False
    for line in jobs_body.splitlines():
        if 'if [ ! -d "$EXPORT_DIR" ]' in line:
            in_export_guard = True
        if in_export_guard:
            export_guard_lines.append(line)
            if "tools/validate_archival_oracle.py" in line:
                break
    export_guard = "\n".join(export_guard_lines)
    if not export_guard:
        errors.append(".github/workflows/external-oracle.yml is missing the $EXPORT_DIR empty-fixture guard")
    elif not (
        VALIDATION_OUTCOME_SUCCESS_RE.search(export_guard) and re.search(r"\bexit\s+1\b", export_guard)
    ):
        errors.append(
            ".github/workflows/external-oracle.yml must exit 1 when $EXPORT_DIR is empty after "
            "a passing external validation step"
        )

    return errors


def _parse_pyproject_readme_and_excludes(source: str) -> tuple[str | None, list[str]]:
    """Extract [project].readme path and [tool.maturin].exclude patterns."""
    data = tomllib.loads(source)
    raw_readme = data.get("project", {}).get("readme")
    readme: str | None = None
    if isinstance(raw_readme, str):
        readme = raw_readme.strip()
    elif isinstance(raw_readme, dict) and isinstance(raw_readme.get("file"), str):
        readme = raw_readme["file"].strip()
    raw_excludes = data.get("tool", {}).get("maturin", {}).get("exclude", [])
    excludes: list[str] = []
    if isinstance(raw_excludes, list):
        for item in raw_excludes:
            if isinstance(item, str) and item.strip():
                excludes.append(item.strip())
            elif isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"].strip():
                excludes.append(item["path"].strip())
    return readme, excludes


def _maturin_exclude_matches_path(pattern: str, rel_path: str) -> bool:
    """Return True if a [tool.maturin].exclude glob pattern matches a normalized relative path."""
    pat = pattern.strip().lstrip("./")
    if not pat:
        return False
    if pat == rel_path or fnmatch.fnmatchcase(rel_path, pat):
        return True
    if pat.startswith("**/") and fnmatch.fnmatchcase(rel_path, pat[3:]):
        return True
    return False


def check_pyproject_sdist_source(source: str, label: str = "pyproject.toml") -> list[str]:
    """Reject [tool.maturin].exclude patterns that exclude [project].readme from sdists."""
    readme, excludes = _parse_pyproject_readme_and_excludes(source)
    if not readme:
        return []
    readme_norm = readme.lstrip("./")
    errors: list[str] = []
    for pat in excludes:
        if _maturin_exclude_matches_path(pat, readme_norm):
            errors.append(
                f"{label}: [tool.maturin].exclude pattern {pat!r} excludes [project].readme "
                f"({readme_norm!r}) — remove it or exclude specific non-package files instead"
            )
    return errors


def scan_pyproject_sdist(root: pathlib.Path) -> list[str]:
    """Fail if pyproject.toml excludes [project].readme via [tool.maturin].exclude."""
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return []
    return check_pyproject_sdist_source(
        pyproject.read_text(encoding="utf-8", errors="ignore"), "pyproject.toml"
    )


def _extract_workflow_job_blocks(source: str) -> dict[str, list[str]]:
    """Extract top-level job blocks under `jobs:` keyed by job ID."""
    blocks: dict[str, list[str]] = {}
    in_jobs = False
    current_job: str | None = None
    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            in_jobs = stripped == "jobs:"
            current_job = None
            continue
        if not in_jobs:
            continue
        if indent == 2 and stripped.endswith(":"):
            current_job = stripped[:-1].strip()
            blocks[current_job] = []
            continue
        if current_job is not None:
            blocks[current_job].append(raw_line)
    return blocks


def _job_needs_includes(job_lines: list[str], target: str) -> bool:
    """Return True if a workflow job's `needs:` clause references `target`."""
    for idx, line in enumerate(job_lines):
        stripped = line.split("#", 1)[0].strip()
        if not stripped.startswith("needs:"):
            continue
        rest = stripped.split(":", 1)[1].strip()
        if rest:
            if rest.startswith("[") and rest.endswith("]"):
                items = [item.strip().strip("\"'") for item in rest[1:-1].split(",")]
                return target in items
            return rest.strip("\"'") == target
        base_indent = len(line) - len(line.lstrip(" "))
        for follow in job_lines[idx + 1 :]:
            f_stripped = follow.split("#", 1)[0].strip()
            if not f_stripped:
                continue
            f_indent = len(follow) - len(follow.lstrip(" "))
            if f_indent <= base_indent:
                break
            if f_stripped.startswith("-"):
                item = f_stripped[1:].strip().strip("\"'")
                if item == target:
                    return True
    return False


def check_sdist_workflow_source(
    source: str,
    label: str = ".github/workflows/build-wheels.yml",
) -> list[str]:
    """Verify build-wheels.yml builds/uploads sdist and wires publish + provenance attestation."""
    errors: list[str] = []
    jobs = _extract_workflow_job_blocks(source)
    sdist_lines = jobs.get("build_sdist")
    if sdist_lines is None:
        errors.append(f"{label}: missing required 'build_sdist' job")
    else:
        sdist_text = "\n".join(sdist_lines)
        if "maturin sdist" not in sdist_text:
            errors.append(f"{label}: job 'build_sdist' must run 'maturin sdist'")
        if not re.search(r"(?m)^\s*name:\s*sdist\s*$", sdist_text):
            errors.append(f"{label}: job 'build_sdist' must upload artifact named 'sdist'")
        if "dist/*.tar.gz" not in sdist_text:
            errors.append(f"{label}: job 'build_sdist' must upload 'dist/*.tar.gz'")

    publish_lines = jobs.get("publish")
    if publish_lines is None:
        errors.append(f"{label}: missing required 'publish' job")
    else:
        if not _job_needs_includes(publish_lines, "build_sdist"):
            errors.append(f"{label}: job 'publish' must include 'build_sdist' in 'needs'")
        publish_text = "\n".join(publish_lines)
        if "actions/attest-build-provenance" not in publish_text:
            errors.append(f"{label}: job 'publish' must attest build provenance")
        elif "artifacts/*.tar.gz" not in publish_text:
            errors.append(
                f"{label}: job 'publish' actions/attest-build-provenance must include 'artifacts/*.tar.gz'"
            )
    return errors


def scan_sdist_workflow(root: pathlib.Path) -> list[str]:
    """Fail if .github/workflows/build-wheels.yml omits sdist build, publish, or attestation wiring."""
    wf = root / ".github" / "workflows" / "build-wheels.yml"
    if not wf.is_file():
        return []
    return check_sdist_workflow_source(
        wf.read_text(encoding="utf-8", errors="ignore"),
        ".github/workflows/build-wheels.yml",
    )


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all non-CPD guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_privacy(root))
    errors.extend(scan_lazy_imports(root))
    errors.extend(scan_dead_code_allows(root))
    errors.extend(scan_rust_rayon_dispatch(root))
    errors.extend(scan_test_naming(root))
    errors.extend(scan_fuzz_coverage(root))
    errors.extend(scan_workflow_pinning(root))
    errors.extend(scan_pyproject_sdist(root))
    errors.extend(scan_sdist_workflow(root))
    errors.extend(scan_standalone_manifest_coverage(root))
    errors.extend(scan_external_oracle_workflow(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
    return errors


RAYON_DISPATCH_ALLOWLIST: frozenset[str] = frozenset(
    {
        "rust/netcdf-planner/src/thread_pool.rs",
        "rust/netcdf-parallel/src/lib.rs",
    }
)
RAYON_DISPATCH_SKIP_DIRS: frozenset[str] = frozenset({"tests", "benches", "examples", "fuzz"})
RAYON_DISPATCH_RE = re.compile(
    r"(?:\.into_par_iter\b|\.par_iter(?:_mut)?\b|\.par_r?chunks(?:_exact)?(?:_mut)?\b"
    r"|\.par_windows\b|\.par_split(?:_mut)?\b|\brayon::)"
)


def _blank_span(chars: list[str], start: int, end: int) -> None:
    """Replace non-newline characters in chars[start:end] with spaces to preserve line numbers."""
    for idx in range(start, end):
        if chars[idx] != "\n":
            chars[idx] = " "


def _strip_rust_comments_and_literals(source: str) -> str:
    """Blank out Rust comments and string/char literals while preserving newlines."""
    n = len(source)
    out = list(source)
    i = 0
    while i < n:
        ch = source[i]
        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            j = i + 2
            while j < n and source[j] != "\n":
                j += 1
            _blank_span(out, i, j)
            i = j
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source[j] == "/" and j + 1 < n and source[j + 1] == "*":
                    depth += 1
                    j += 2
                elif source[j] == "*" and j + 1 < n and source[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            _blank_span(out, i, j)
            i = j
            continue
        # Raw string: r"...", r#"..."#, br#"..."#, cr#"..."#
        is_raw = False
        raw_prefix_start = i
        raw_r_pos = -1
        if ch == "r":
            raw_r_pos = i
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == "r":
            raw_r_pos = i + 1
        if raw_r_pos != -1 and (
            raw_prefix_start == 0
            or not (source[raw_prefix_start - 1].isalnum() or source[raw_prefix_start - 1] == "_")
        ):
            j = raw_r_pos + 1
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                is_raw = True
                j += 1
                closing = '"' + ("#" * hashes)
                end = source.find(closing, j)
                end_pos = n if end == -1 else end + len(closing)
                _blank_span(out, raw_prefix_start, end_pos)
                i = end_pos
        if is_raw:
            continue
        # Normal / byte / C string
        str_start = -1
        quote_pos = -1
        if ch == '"':
            str_start = i
            quote_pos = i
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
            if i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"):
                str_start = i
                quote_pos = i + 1
        if str_start != -1:
            j = quote_pos + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == '"':
                    j += 1
                    break
                j += 1
            _blank_span(out, str_start, min(j, n))
            i = min(j, n)
            continue
        # Byte or char literal (distinguished from 'lifetime)
        char_start = -1
        tick_pos = -1
        if ch == "'":
            char_start = i
            tick_pos = i
        elif ch == "b" and i + 1 < n and source[i + 1] == "'":
            if i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"):
                char_start = i
                tick_pos = i + 1
        if char_start != -1 and tick_pos + 1 < n:
            if source[tick_pos + 1] == "\\":
                j = tick_pos + 2
                if j < n:
                    j += 1
                while j < n and j - tick_pos <= 14 and source[j] != "\n":
                    if source[j] == "'":
                        _blank_span(out, char_start, j + 1)
                        i = j + 1
                        char_start = -2
                        break
                    j += 1
                if char_start == -2:
                    continue
            elif tick_pos + 2 < n and source[tick_pos + 2] == "'" and source[tick_pos + 1] not in ("'", "\n"):
                _blank_span(out, char_start, tick_pos + 3)
                i = tick_pos + 3
                continue
        i += 1
    return "".join(out)


def _split_top_level_args(text: str) -> list[str]:
    """Split comma-separated arguments at parenthesis depth 0."""
    args: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            part = text[start:idx].strip()
            if part:
                args.append(part)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        args.append(tail)
    return args


def _is_cfg_test_attribute(attr_inner: str) -> bool:
    """Return True if an attribute body (inside #[...]) gates a #[cfg(test)] item."""
    compact = re.sub(r"\s+", "", attr_inner)
    if not (compact.startswith("cfg(") and compact.endswith(")")):
        return False
    inner = compact[4:-1]
    if inner == "test":
        return True
    if inner.startswith("all(") and inner.endswith(")"):
        return "test" in _split_top_level_args(inner[4:-1])
    return False


def strip_rust_cfg_test_blocks(source: str) -> str:
    """Return source with comments, literals, and #[cfg(test)] items blanked out (preserving line numbers)."""
    clean = _strip_rust_comments_and_literals(source)
    n = len(clean)
    out = list(clean)
    i = 0
    while i < n:
        if clean[i] == "#" and i + 1 < n and clean[i + 1] == "[":
            # Parse outer attribute #[ ... ]
            attr_start = i
            j = i + 2
            bracket_depth = 1
            while j < n and bracket_depth > 0:
                if clean[j] == "[":
                    bracket_depth += 1
                elif clean[j] == "]":
                    bracket_depth -= 1
                j += 1
            attr_inner = clean[attr_start + 2 : j - 1]
            if _is_cfg_test_attribute(attr_inner):
                # Consume any stacked attributes before the item body
                k = j
                while k < n:
                    while k < n and clean[k].isspace():
                        k += 1
                    if k + 1 < n and clean[k] == "#" and clean[k + 1] == "[":
                        k += 2
                        bdepth = 1
                        while k < n and bdepth > 0:
                            if clean[k] == "[":
                                bdepth += 1
                            elif clean[k] == "]":
                                bdepth -= 1
                            k += 1
                        continue
                    break
                # Consume item header until balanced { ... } or ;
                brace_depth = 0
                saw_brace = False
                while k < n:
                    ch = clean[k]
                    if ch == "{":
                        brace_depth += 1
                        saw_brace = True
                    elif ch == "}":
                        if brace_depth > 0:
                            brace_depth -= 1
                            if saw_brace and brace_depth == 0:
                                k += 1
                                break
                    elif ch == ";" and not saw_brace:
                        k += 1
                        break
                    k += 1
                _blank_span(out, attr_start, min(k, n))
                i = min(k, n)
                continue
            i = j
            continue
        i += 1
    return "".join(out)


def check_rust_rayon_dispatch_source(source: str, rel_path: str) -> list[str]:
    """Reject direct Rayon calls outside the explicit dispatcher allowlist and #[cfg(test)] items."""
    if rel_path in RAYON_DISPATCH_ALLOWLIST:
        return []
    stripped = strip_rust_cfg_test_blocks(source)
    orig_lines = source.splitlines()
    errors: list[str] = []
    for lineno, line in enumerate(stripped.splitlines(), 1):
        if RAYON_DISPATCH_RE.search(line):
            snippet = orig_lines[lineno - 1].strip() if lineno - 1 < len(orig_lines) else line.strip()
            errors.append(
                f"direct Rayon dispatch outside centralized parallel.rs allowlist: "
                f"{rel_path}:{lineno}: {snippet}"
            )
    return errors


def scan_rust_rayon_dispatch(root: pathlib.Path) -> list[str]:
    """Fail if non-test Rust modules outside the allowlist invoke Rayon directly."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs" or path.name == "tests.rs":
            continue
        rel = path.relative_to(root)
        if set(rel.parts) & RAYON_DISPATCH_SKIP_DIRS:
            continue
        rel_str = rel.as_posix()
        if rel_str in RAYON_DISPATCH_ALLOWLIST:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_rust_rayon_dispatch_source(text, rel_str))
    return errors


@dataclass(frozen=True)
class ElfSymbolProfile:
    """Parsed symbol-prefix breakdown and Rayon symbol count from `nm` output."""

    total_bytes: int
    total_symbols: int
    rayon_symbols: int
    top_prefixes: tuple[tuple[str, int, int], ...]
    symbols_stripped: bool = False


def parse_size_a_sections(text: str) -> dict[str, int]:
    """Parse `size -A` / `llvm-size -A` output into `{section_name: bytes}`."""
    sections: dict[str, int] = {}
    for raw in text.splitlines():
        parts = raw.split()
        if len(parts) >= 2 and parts[0].startswith(".") and parts[1].isdigit():
            sections[parts[0]] = int(parts[1])
    return sections


def _symbol_prefix(sym: str) -> str:
    if sym.startswith("_R"):
        m_crate = re.search(r"Cs[0-9A-Za-z]+_([1-9][0-9]*)([A-Za-z_][A-Za-z0-9_]*)", sym)
        if m_crate:
            clen = int(m_crate.group(1))
            if len(m_crate.group(2)) >= clen:
                return m_crate.group(2)[:clen]
    head = sym.split("<", 1)[0].strip()
    if head:
        return "::".join(head.split("::")[:2])
    if "::" in sym:
        return "::".join(sym.lstrip("<").split("::")[:2])
    return sym[:40]


def parse_nm_symbol_profile(text: str, *, top_n: int = 10) -> ElfSymbolProfile:
    """Parse `nm --defined-only --demangle --size-sort -S -t d` (or 3-col `--size-sort`) output."""
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    total_bytes = 0
    total_symbols = 0
    rayon_symbols = 0
    for raw in text.splitlines():
        tokens = raw.strip().split(None, 3)
        if len(tokens) == 4 and tokens[0].isdigit() and tokens[1].isdigit() and len(tokens[2]) == 1:
            sz = int(tokens[1])
            sym = tokens[3]
        elif len(tokens) >= 3 and tokens[0].isdigit() and len(tokens[1]) == 1:
            parts3 = raw.strip().split(None, 2)
            sz = int(parts3[0])
            sym = parts3[2]
        else:
            continue
        total_bytes += sz
        total_symbols += 1
        if "rayon" in sym:
            rayon_symbols += 1
        prefix = _symbol_prefix(sym)
        totals[prefix] += sz
        counts[prefix] += 1
    top = tuple((k, v, counts[k]) for k, v in totals.most_common(top_n))
    return ElfSymbolProfile(
        total_bytes=total_bytes,
        total_symbols=total_symbols,
        rayon_symbols=rayon_symbols,
        top_prefixes=top,
        symbols_stripped=(total_symbols == 0),
    )


def evaluate_elf_profile_gate(
    *,
    profile: ElfSymbolProfile,
    wheel_bytes: int | None,
    max_rayon_syms: int | None,
    max_wheel_bytes: int | None,
) -> list[str]:
    """Validate symbol-count and wheel-size budgets against parsed measurements."""
    errors: list[str] = []
    if max_rayon_syms is not None:
        if profile.symbols_stripped:
            errors.append(
                f"Cannot enforce Rayon symbol budget ({max_rayon_syms}): "
                "ELF binary has no .symtab (stripped); build with CARGO_PROFILE_*_STRIP=none before profiling"
            )
        elif profile.rayon_symbols > max_rayon_syms:
            errors.append(f"Rayon symbol count {profile.rayon_symbols} exceeds budget {max_rayon_syms}")
    if max_wheel_bytes is not None and wheel_bytes is not None:
        if wheel_bytes > max_wheel_bytes:
            errors.append(f"Wheel size {wheel_bytes} bytes exceeds budget {max_wheel_bytes} bytes")
    return errors


def format_elf_profile_markdown(
    *,
    artifact_name: str,
    sections: dict[str, int],
    profile: ElfSymbolProfile,
    wheel_bytes: int | None,
    max_rayon_syms: int | None,
    max_wheel_bytes: int | None,
) -> str:
    """Render a concise Markdown summary for `$GITHUB_STEP_SUMMARY`."""
    lines = [
        f"### ELF Symbol & Size Profile (`{artifact_name}`)",
        "",
        "| Metric | Value | Budget |",
        "| --- | ---: | ---: |",
    ]
    for sec in (".text", ".rodata", ".eh_frame", ".gcc_except_table"):
        if sec in sections:
            lines.append(f"| `{sec}` | {sections[sec] / 1024.0:.1f} KiB ({sections[sec]} B) | — |")
    rayon_val = "stripped (no `.symtab`)" if profile.symbols_stripped else str(profile.rayon_symbols)
    rayon_cap = str(max_rayon_syms) if max_rayon_syms is not None else "—"
    lines.append(f"| Rayon symbols | {rayon_val} | {rayon_cap} |")
    if wheel_bytes is not None:
        whl_cap = (
            f"{max_wheel_bytes / (1024.0 * 1024.0):.2f} MiB ({max_wheel_bytes} B)"
            if max_wheel_bytes is not None
            else "—"
        )
        lines.append(
            f"| Wheel size | {wheel_bytes / (1024.0 * 1024.0):.2f} MiB ({wheel_bytes} B) | {whl_cap} |"
        )
    if profile.top_prefixes:
        lines.extend(
            [
                "",
                "| Top symbol prefix | Size (KiB) | Symbols |",
                "| --- | ---: | ---: |",
            ]
        )
        for prefix, sz, cnt in profile.top_prefixes:
            lines.append(f"| `{prefix}` | {sz / 1024.0:.1f} | {cnt} |")
    lines.append("")
    return "\n".join(lines)


def run_elf_profile(
    binary_path: pathlib.Path,
    *,
    wheel_path: pathlib.Path | None = None,
    summary_path: str | None = None,
    max_rayon_syms: int | None = None,
    max_wheel_bytes: int | None = None,
) -> list[str]:
    """Profile an already-built shared object with zero rebuild and check size/symbol budgets."""
    if not binary_path.is_file():
        return [f"ELF profile target does not exist: {binary_path}"]
    wheel_bytes: int | None = None
    if wheel_path is not None:
        if not wheel_path.is_file():
            return [f"Wheel file does not exist: {wheel_path}"]
        wheel_bytes = wheel_path.stat().st_size

    tool_errors: list[str] = []
    sections: dict[str, int] = {}
    size_cmd = shutil.which("size") or shutil.which("llvm-size")
    if size_cmd:
        proc = subprocess.run([size_cmd, "-A", str(binary_path)], text=True, capture_output=True, check=False)
        if proc.returncode == 0:
            sections = parse_size_a_sections(proc.stdout)
        elif max_rayon_syms is not None:
            detail = (proc.stderr or proc.stdout).strip()
            tool_errors.append(
                f"ELF size tool failed ({size_cmd} -A exited {proc.returncode}) on {binary_path}: {detail}"
            )
    elif max_rayon_syms is not None:
        tool_errors.append("ELF profiling tool missing: neither 'size' nor 'llvm-size' found in PATH")

    profile = ElfSymbolProfile(
        total_bytes=0,
        total_symbols=0,
        rayon_symbols=0,
        top_prefixes=(),
        symbols_stripped=True,
    )
    nm_unavailable_or_failed = False
    nm_cmd = shutil.which("nm") or shutil.which("llvm-nm")
    if nm_cmd:
        proc = subprocess.run(
            [nm_cmd, "--defined-only", "--demangle", "--size-sort", "-S", "-t", "d", str(binary_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            profile = parse_nm_symbol_profile(proc.stdout, top_n=10)
        elif proc.returncode != 0:
            nm_unavailable_or_failed = True
            if max_rayon_syms is not None:
                detail = (proc.stderr or proc.stdout).strip()
                tool_errors.append(
                    f"ELF symbol tool failed ({nm_cmd} exited {proc.returncode}) on {binary_path}: {detail}"
                )
        elif "no symbols" in (proc.stderr + proc.stdout).lower():
            print(f"[elf-profile] NOTE: {binary_path.name} has no .symtab (already stripped)")
    else:
        nm_unavailable_or_failed = True
        if max_rayon_syms is not None:
            tool_errors.append("ELF profiling tool missing: neither 'nm' nor 'llvm-nm' found in PATH")

    md = format_elf_profile_markdown(
        artifact_name=binary_path.name,
        sections=sections,
        profile=profile,
        wheel_bytes=wheel_bytes,
        max_rayon_syms=max_rayon_syms,
        max_wheel_bytes=max_wheel_bytes,
    )
    print(md, flush=True)
    if summary_path:
        with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")

    gate_errors = evaluate_elf_profile_gate(
        profile=profile,
        wheel_bytes=wheel_bytes,
        max_rayon_syms=None if nm_unavailable_or_failed else max_rayon_syms,
        max_wheel_bytes=max_wheel_bytes,
    )
    return tool_errors + gate_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all static repository guardrails plus built-in CPD.",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR-diff added-line checks.",
    )
    parser.add_argument(
        "--strict-oversized",
        action="store_true",
        help="Promote oversized-file PR growth advisories (>3000 LOC) to errors.",
    )
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run built-in pure-Python rolling-hash copy-paste detection on src/ and rust/.",
    )
    parser.add_argument("--cpd-threshold", type=float, default=2.0, help="Max allowed duplication %%.")
    parser.add_argument("--cpd-min-lines", type=int, default=30, help="Minimum lines per clone.")
    parser.add_argument("--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone.")
    parser.add_argument("--cpd-workers", type=int, default=0, help="Worker processes (0 = auto).")
    parser.add_argument("--cpd-summary", default=None, help="Optional Markdown summary output file.")
    parser.add_argument(
        "--jscpd",
        action="store_true",
        help="Also emit an optional advisory jscpd report if Node/jscpd is available.",
    )
    parser.add_argument(
        "--elf-profile",
        default=None,
        help="Path to an already-built shared object (.so) for zero-rebuild section & symbol profiling.",
    )
    parser.add_argument("--wheel", default=None, help="Optional built .whl path to check byte budget.")
    parser.add_argument(
        "--summary", default=None, help="Optional Markdown summary file (e.g. GITHUB_STEP_SUMMARY)."
    )
    parser.add_argument(
        "--max-rayon-syms", type=int, default=None, help="Fail if Rayon symbol count exceeds N."
    )
    parser.add_argument(
        "--max-wheel-bytes", type=int, default=None, help="Fail if wheel size exceeds M bytes."
    )
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent

    if args.elf_profile and not args.all:
        elf_errors = run_elf_profile(
            pathlib.Path(args.elf_profile),
            wheel_path=pathlib.Path(args.wheel) if args.wheel else None,
            summary_path=args.summary,
            max_rayon_syms=args.max_rayon_syms,
            max_wheel_bytes=args.max_wheel_bytes,
        )
        if elf_errors:
            for err in elf_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print("ELF_PROFILE_OK")
        return 0

    errors = run_all(root, base_ref=args.base_ref)
    if args.base_ref:
        for advisory in collect_oversized_file_advisories(root, args.base_ref):
            if args.strict_oversized:
                errors.append(advisory)
            else:
                print(f"ADVISORY: {advisory}")
    if args.cpd or args.all:
        _, cpd_errors = run_cpd(
            root,
            min_lines=args.cpd_min_lines,
            min_tokens=args.cpd_min_tokens,
            threshold=args.cpd_threshold,
            workers=args.cpd_workers or None,
            summary_path=args.cpd_summary,
        )
        errors.extend(cpd_errors)
    if args.jscpd:
        run_jscpd_advisory(root, args.cpd_threshold, args.cpd_summary)
    if args.elf_profile:
        errors.extend(
            run_elf_profile(
                pathlib.Path(args.elf_profile),
                wheel_path=pathlib.Path(args.wheel) if args.wheel else None,
                summary_path=args.summary,
                max_rayon_syms=args.max_rayon_syms,
                max_wheel_bytes=args.max_wheel_bytes,
            )
        )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    suffix = f" (diff base={args.base_ref})" if args.base_ref else ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
