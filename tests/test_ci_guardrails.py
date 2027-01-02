"""Offline unit tests for tools/check_ci_guardrails.py standalone manifest coverage."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_guardrails():
    path = REPO_ROOT / "tools" / "check_ci_guardrails.py"
    spec = importlib.util.spec_from_file_location("check_ci_guardrails", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_ci_guardrails"] = mod
    spec.loader.exec_module(mod)
    return mod


guardrails = _load_guardrails()


def test_standalone_manifest_coverage_passes_on_repo() -> None:
    assert guardrails.scan_standalone_manifest_coverage(REPO_ROOT) == []


def test_standalone_manifest_coverage_flags_missing_entries(tmp_path: pathlib.Path) -> None:
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["rust/core"]\nexclude = ["fuzz", "rust/extra", "docs-only"]\n',
        encoding="utf-8",
    )
    (tmp_path / "fuzz").mkdir()
    (tmp_path / "fuzz" / "Cargo.toml").write_text('[package]\nname = "f"\n', encoding="utf-8")
    (tmp_path / "rust" / "extra").mkdir(parents=True)
    (tmp_path / "rust" / "extra" / "Cargo.toml").write_text('[package]\nname = "extra"\n', encoding="utf-8")
    (tmp_path / "docs-only").mkdir()

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "security.yml").write_text(
        """name: Security
on:
  push:
    paths:
      - "Cargo.toml"
      - "rust/**/Cargo.toml"
  pull_request:
    paths:
      - "Cargo.toml"
      - "rust/**/Cargo.toml"
jobs:
  check:
    steps:
      - run: cargo deny --manifest-path rust/extra/Cargo.toml --config deny.toml check
""",
        encoding="utf-8",
    )
    (tmp_path / ".github" / "dependabot.yml").write_text(
        """version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
  - package-ecosystem: "cargo"
    directory: "/rust/extra"
""",
        encoding="utf-8",
    )

    errs = guardrails.scan_standalone_manifest_coverage(tmp_path)
    assert any("fuzz/Cargo.toml" in e and "on.push.paths" in e for e in errs)
    assert any("fuzz/Cargo.toml" in e and "on.pull_request.paths" in e for e in errs)
    assert any("fuzz/Cargo.toml" in e and "security.yml" in e and "not audited" in e for e in errs)
    assert any("/fuzz" in e and "dependabot.yml" in e for e in errs)
    assert not any("rust/extra" in e for e in errs)
    assert not any("docs-only" in e for e in errs)


def test_external_oracle_workflow_passes_on_repo() -> None:
    assert guardrails.scan_external_oracle_workflow(REPO_ROOT) == []


def test_external_oracle_workflow_flags_missing_triggers_and_fail_open_export(
    tmp_path: pathlib.Path,
) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "external-oracle.yml").write_text(
        """name: External Oracle Validation
on:
  pull_request:
    branches: [main]
    paths:
      - "rust/hdf5-writer/**"
      - "rust/netcdf-writer/**"
jobs:
  external-oracle:
    steps:
      - name: Run external validation
        run: cargo test -p hdf5-writer --test external_validation -- --ignored
      - name: Run archival structural & CLI hygiene
        if: always()
        env:
          EXPORT_DIR: /tmp/exported
        run: |
          if [ ! -d "$EXPORT_DIR" ] || ! find "$EXPORT_DIR" -maxdepth 1 -type f -print -quit | grep -q .; then
            exit 0
          fi
          python -B tools/validate_archival_oracle.py "$EXPORT_DIR"
""",
        encoding="utf-8",
    )

    errs = guardrails.scan_external_oracle_workflow(tmp_path)
    assert any("missing an on.push trigger for main" in e for e in errs)
    assert any("on.pull_request.paths" in e and "rust/hdf5-core/src/lib.rs" in e for e in errs)
    assert any("on.pull_request.paths" in e and "rust/io-guard/src/lib.rs" in e for e in errs)
    assert any("on.pull_request.paths" in e and "Cargo.toml" in e for e in errs)
    assert any("id: external-validation" in e for e in errs)
    assert any("VALIDATION_OUTCOME" in e for e in errs)
    assert any("exit 1" in e for e in errs)


def test_external_oracle_workflow_accepts_block_branch_list_and_fail_closed_guard(
    tmp_path: pathlib.Path,
) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "external-oracle.yml").write_text(
        """name: External Oracle Validation
on:
  push:
    branches:
      - main
    paths:
      - "Cargo.toml"
      - "Cargo.lock"
      - "rust/hdf5-core/**"
      - "rust/hdf5-reader/**"
      - "rust/hdf5-writer/**"
      - "rust/io-guard/**"
      - "rust/netcdf-core/**"
      - "rust/netcdf-reader/**"
      - "rust/netcdf-writer/**"
  pull_request:
    branches: [main]
    paths:
      - "Cargo.toml"
      - "Cargo.lock"
      - "rust/hdf5-core/**"
      - "rust/hdf5-reader/**"
      - "rust/hdf5-writer/**"
      - "rust/io-guard/**"
      - "rust/netcdf-core/**"
      - "rust/netcdf-reader/**"
      - "rust/netcdf-writer/**"
jobs:
  external-oracle:
    steps:
      - name: Run external validation
        id: external-validation
        run: cargo test -p hdf5-writer --test external_validation -- --ignored
      - name: Run archival structural & CLI hygiene
        if: always()
        env:
          EXPORT_DIR: /tmp/exported
          VALIDATION_OUTCOME: ${{ steps.external-validation.outcome }}
        run: |
          if [ ! -d "$EXPORT_DIR" ] || ! find "$EXPORT_DIR" -maxdepth 1 -type f -print -quit | grep -q .; then
            if [ "${VALIDATION_OUTCOME:-}" = "success" ]; then
              exit 1
            fi
            exit 0
          fi
          python -B tools/validate_archival_oracle.py "$EXPORT_DIR"
""",
        encoding="utf-8",
    )

    assert guardrails.scan_external_oracle_workflow(tmp_path) == []


def test_workflow_hardening_guardrails() -> None:
    assert guardrails.scan_workflow_pinning(REPO_ROOT) == []

    missing_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n  publish:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in missing_timeout)

    step_only_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - run: echo ok\n"
        "        timeout-minutes: 5\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in step_only_timeout)

    floating_ubuntu = guardrails.check_workflow_pinning_source(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("ubuntu-latest" in e for e in floating_ubuntu)

    bare_docker_pull = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        '          docker pull "$IMAGE"\n',
        ".github/workflows/build-wheels.yml",
    )
    assert any("docker pull" in e for e in bare_docker_pull)

    missing_labeled = guardrails.check_workflow_pinning_source(
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("labeled" in e for e in missing_labeled)

    valid_flow = (
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "    types: [opened, synchronize, reopened, labeled]\n"
        "jobs:\n"
        "  build_linux:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 45\n"
        "    steps:\n"
        "      - run: |\n"
        "          for attempt in 1 2 3; do\n"
        '            if docker pull "$IMAGE"; then\n'
        "              break\n"
        "            fi\n"
        "            sleep $((attempt * 5))\n"
        "          done\n"
        "  build_windows:\n"
        "    runs-on: windows-latest\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_flow, ".github/workflows/build-wheels.yml") == []

    valid_block = (
        "on:\n"
        "  pull_request:\n"
        "    types:\n"
        "      - opened\n"
        "      - labeled\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_block, ".github/workflows/build-wheels.yml") == []


def test_rayon_dispatch_guardrail() -> None:
    assert guardrails.scan_rust_rayon_dispatch(REPO_ROOT) == []

    # Business module using Rayon directly must be flagged with exact line numbers.
    bad = "fn compute(xs: &[i32]) -> i32 {\n    use rayon::prelude::*;\n    xs.par_iter().sum()\n}\n"
    errs = guardrails.check_rust_rayon_dispatch_source(bad, "rust/hdf5-reader/src/dataset.rs")
    assert len(errs) == 2
    assert "dataset.rs:2:" in errs[0]
    assert "dataset.rs:3:" in errs[1]

    # Allowlisted dispatchers are exempt.
    assert guardrails.check_rust_rayon_dispatch_source(bad, "rust/netcdf-parallel/src/lib.rs") == []
    assert guardrails.check_rust_rayon_dispatch_source(bad, "rust/netcdf-planner/src/thread_pool.rs") == []

    # #[cfg(test)] items, comments, and string literals are exempt, while #[cfg(not(test))] is checked.
    with_tests_and_literals = (
        "fn prod_ok() -> &'static str {\n"
        "    // rayon::join should not trigger inside comments\n"
        '    let _s = "xs.par_iter() inside string";\n'
        '    let _raw = r#"#[cfg(test)] fn fake() { xs.into_par_iter(); }"#;\n'
        "    _raw\n"
        "}\n"
        "\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use rayon::prelude::*;\n"
        "    #[test]\n"
        "    fn ok() {\n"
        '        let s = "{ unbalanced }";\n'
        "        let _ = (0..4).into_par_iter().sum::<i32>();\n"
        "        let _ = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "#[cfg(not(test))]\n"
        "fn sneaky(xs: &mut [u8]) {\n"
        "    xs.par_chunks_mut(4).for_each(|_| {});\n"
        "}\n"
    )
    errs_mixed = guardrails.check_rust_rayon_dispatch_source(
        with_tests_and_literals, "rust/netcdf-reader/src/batch.rs"
    )
    assert len(errs_mixed) == 1
    assert "batch.rs:21:" in errs_mixed[0]


def test_elf_profile_parsers_and_budget_gates(tmp_path: pathlib.Path) -> None:
    size_out = (
        "lib_netcdfrust_rs.so  :\n"
        "section                 size       addr\n"
        ".text                8000000     374656\n"
        ".rodata               500000    8374656\n"
        ".eh_frame             900000    8874656\n"
        ".gcc_except_table     300000    9774656\n"
        "Total                9700000\n"
    )
    sections = guardrails.parse_size_a_sections(size_out)
    assert sections[".text"] == 8_000_000
    assert sections[".eh_frame"] == 900_000

    nm_out = (
        "00000000001000 0000000000002048 t rayon::iter::plumbing::bridge\n"
        "00000000002000 0000000000001024 t rayon_core::registry::Registry::new\n"
        "00000000003000 0000000000004096 t hdf5_reader::dataset::Dataset::read_array\n"
        "00000000004000 0000000000000512 t <rayon::range::Iter<usize> as rayon::iter::ParallelIterator>::drive_unindexed\n"
    )
    prof = guardrails.parse_nm_symbol_profile(nm_out, top_n=10)
    assert not prof.symbols_stripped
    assert prof.total_symbols == 4
    assert prof.rayon_symbols == 3
    assert prof.top_prefixes[0][0] == "hdf5_reader::dataset"
    assert prof.top_prefixes[0][1] == 4096

    # Also support 3-column GNU `nm --size-sort -t d` (without `-S`) and Rust v0 mangled fallback.
    nm_3col = (
        "0000000000002048 t _RNvCsabc123_10rayon_core4join\n"
        "0000000000004096 t _RNvCsdef456_11hdf5_reader7dataset4read\n"
    )
    prof3 = guardrails.parse_nm_symbol_profile(nm_3col, top_n=10)
    assert not prof3.symbols_stripped
    assert prof3.total_symbols == 2
    assert prof3.rayon_symbols == 1
    assert prof3.top_prefixes[0] == ("hdf5_reader", 4096, 1)

    assert (
        guardrails.evaluate_elf_profile_gate(
            profile=prof,
            wheel_bytes=5_000_000,
            max_rayon_syms=5,
            max_wheel_bytes=6_000_000,
        )
        == []
    )
    gate_errs = guardrails.evaluate_elf_profile_gate(
        profile=prof,
        wheel_bytes=6_500_000,
        max_rayon_syms=2,
        max_wheel_bytes=6_000_000,
    )
    assert any("Rayon symbol count 3 exceeds budget 2" in e for e in gate_errs)
    assert any("Wheel size 6500000 bytes exceeds budget 6000000 bytes" in e for e in gate_errs)

    stripped_prof = guardrails.parse_nm_symbol_profile("")
    assert stripped_prof.symbols_stripped
    stripped_errs = guardrails.evaluate_elf_profile_gate(
        profile=stripped_prof,
        wheel_bytes=5_000_000,
        max_rayon_syms=2,
        max_wheel_bytes=6_000_000,
    )
    assert any("no .symtab" in e and "CARGO_PROFILE_*_STRIP=none" in e for e in stripped_errs)
    assert (
        guardrails.evaluate_elf_profile_gate(
            profile=stripped_prof,
            wheel_bytes=5_000_000,
            max_rayon_syms=None,
            max_wheel_bytes=6_000_000,
        )
        == []
    )

    md = guardrails.format_elf_profile_markdown(
        artifact_name="lib_netcdfrust_rs.so",
        sections=sections,
        profile=prof,
        wheel_bytes=5_000_000,
        max_rayon_syms=5,
        max_wheel_bytes=6_000_000,
    )
    assert "### ELF Symbol & Size Profile" in md
    assert "`.text`" in md
    assert "| Rayon symbols | 3 | 5 |" in md

    dummy_so = tmp_path / "dummy.so"
    dummy_so.write_bytes(b"\x7fELF")
    dummy_whl = tmp_path / "dummy.whl"
    dummy_whl.write_bytes(b"PK\x05\x06" + b"\x00" * 100)
    summary_md = tmp_path / "summary.md"
    whl_errs = guardrails.run_elf_profile(
        dummy_so,
        wheel_path=dummy_whl,
        summary_path=str(summary_md),
        max_wheel_bytes=50,
    )
    assert any("exceeds budget 50 bytes" in e for e in whl_errs)
    assert "ELF Symbol & Size Profile" in summary_md.read_text(encoding="utf-8")


def test_elf_profile_fail_closed_gate(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_errs = guardrails.run_elf_profile(tmp_path / "missing.so", max_rayon_syms=320)
    assert any("does not exist" in e for e in missing_errs)

    so_path = tmp_path / "lib_netcdfrust_rs.unstripped.so"
    so_path.write_bytes(b"\x7fELF")
    whl_path = tmp_path / "netcdf_rust.whl"
    whl_path.write_bytes(b"PK\x05\x06" + b"\x00" * 100)

    size_out = (
        "lib_netcdfrust_rs.unstripped.so  :\n"
        "section                 size       addr\n"
        ".text                8000000     374656\n"
        ".rodata               500000    8374656\n"
        ".eh_frame             900000    8874656\n"
        ".gcc_except_table     300000    9774656\n"
    )
    nm_valid_out = (
        "00000000001000 0000000000002048 t rayon::iter::plumbing::bridge\n"
        "00000000002000 0000000000001024 t rayon_core::registry::Registry::new\n"
        "00000000003000 0000000000004096 t hdf5_reader::dataset::Dataset::read_array\n"
        "00000000004000 0000000000000512 t <rayon::range::Iter<usize> as rayon::iter::ParallelIterator>::drive_unindexed\n"
    )

    # 1. Stripped binary (nm exits 0 with empty stdout / "no symbols") must fail closed.
    monkeypatch.setattr(guardrails.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _run_stripped(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "size" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout=size_out, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="nm: lib_netcdfrust_rs.so: no symbols\n")

    monkeypatch.setattr(guardrails.subprocess, "run", _run_stripped)
    stripped_errs = guardrails.run_elf_profile(so_path, max_rayon_syms=320)
    assert any("no .symtab" in e for e in stripped_errs)

    # 2. Missing nm / llvm-nm must fail closed.
    monkeypatch.setattr(
        guardrails.shutil,
        "which",
        lambda name: "/usr/bin/size" if name in ("size", "llvm-size") else None,
    )
    missing_nm_errs = guardrails.run_elf_profile(so_path, max_rayon_syms=320)
    assert any("nm" in e and "missing" in e for e in missing_nm_errs)
    assert not any("no .symtab" in e for e in missing_nm_errs)

    # 3. Failing nm (non-zero exit) must fail closed.
    monkeypatch.setattr(guardrails.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _run_nm_fail(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "size" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout=size_out, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="nm: file format not recognized\n")

    monkeypatch.setattr(guardrails.subprocess, "run", _run_nm_fail)
    nm_fail_errs = guardrails.run_elf_profile(so_path, max_rayon_syms=320)
    assert any("ELF symbol tool failed" in e and "exited 1" in e for e in nm_fail_errs)
    assert not any("no .symtab" in e for e in nm_fail_errs)

    # 4. Missing or failing size / llvm-size must fail closed.
    monkeypatch.setattr(
        guardrails.shutil,
        "which",
        lambda name: "/usr/bin/nm" if name in ("nm", "llvm-nm") else None,
    )

    def _run_valid_nm(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=nm_valid_out, stderr="")

    monkeypatch.setattr(guardrails.subprocess, "run", _run_valid_nm)
    missing_size_errs = guardrails.run_elf_profile(so_path, max_rayon_syms=5)
    assert any("size" in e and "missing" in e for e in missing_size_errs)

    monkeypatch.setattr(guardrails.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _run_size_fail(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "size" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="size: file truncated\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=nm_valid_out, stderr="")

    monkeypatch.setattr(guardrails.subprocess, "run", _run_size_fail)
    size_fail_errs = guardrails.run_elf_profile(so_path, max_rayon_syms=5)
    assert any("ELF size tool failed" in e and "exited 1" in e for e in size_fail_errs)

    # 5. Valid unstripped binary passes under budget and fails over budget with Markdown summary.
    def _run_valid_both(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "size" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout=size_out, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=nm_valid_out, stderr="")

    monkeypatch.setattr(guardrails.subprocess, "run", _run_valid_both)
    summary_md = tmp_path / "valid_summary.md"
    pass_errs = guardrails.run_elf_profile(
        so_path,
        wheel_path=whl_path,
        summary_path=str(summary_md),
        max_rayon_syms=5,
        max_wheel_bytes=1024,
    )
    assert pass_errs == []
    summary_text = summary_md.read_text(encoding="utf-8")
    assert "| Rayon symbols | 3 | 5 |" in summary_text
    assert "| `.text` |" in summary_text
    assert "| Wheel size |" in summary_text

    over_budget_errs = guardrails.run_elf_profile(
        so_path,
        wheel_path=whl_path,
        max_rayon_syms=2,
        max_wheel_bytes=1024,
    )
    assert any("Rayon symbol count 3 exceeds budget 2" in e for e in over_budget_errs)


def test_pyproject_sdist_readme_exclusion_guardrail() -> None:
    assert guardrails.scan_pyproject_sdist(REPO_ROOT) == []

    wildcard_conflict = (
        '[project]\nname = "netcdf-rust"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "*.md"]\n'
    )
    errs = guardrails.check_pyproject_sdist_source(wildcard_conflict)
    assert len(errs) == 1 and "*.md" in errs[0] and "README.md" in errs[0]

    direct_conflict = (
        '[project]\nname = "netcdf-rust"\nreadme = { file = "README.md", content-type = "text/markdown" }\n'
        '[tool.maturin]\nexclude = ["README.md", "**/*.md"]\n'
    )
    errs_direct = guardrails.check_pyproject_sdist_source(direct_conflict)
    assert len(errs_direct) == 2

    clean = (
        '[project]\nname = "netcdf-rust"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "AGENTS.md", "CHANGELOG.md"]\n'
    )
    assert guardrails.check_pyproject_sdist_source(clean) == []


def test_build_wheels_sdist_workflow_guardrail() -> None:
    assert guardrails.scan_sdist_workflow(REPO_ROOT) == []

    missing_sdist = (
        "jobs:\n"
        "  publish:\n"
        "    needs: [preflight, build_linux]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            SHA256SUMS.txt\n"
    )
    errs = guardrails.check_sdist_workflow_source(missing_sdist)
    assert any("missing required 'build_sdist' job" in e for e in errs)
    assert any("include 'build_sdist' in 'needs'" in e for e in errs)
    assert any("artifacts/*.tar.gz" in e for e in errs)

    valid_wf = (
        "jobs:\n"
        "  build_sdist:\n"
        "    needs: [preflight]\n"
        "    steps:\n"
        "      - run: maturin sdist --out dist\n"
        "      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9\n"
        "        with:\n"
        "          name: sdist\n"
        "          path: dist/*.tar.gz\n"
        "  publish:\n"
        "    needs: [preflight, build_linux, build_sdist]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            artifacts/*.tar.gz\n"
        "            SHA256SUMS.txt\n"
    )
    assert guardrails.check_sdist_workflow_source(valid_wf) == []
