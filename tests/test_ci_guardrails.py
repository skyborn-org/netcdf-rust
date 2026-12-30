"""Offline unit tests for tools/check_ci_guardrails.py standalone manifest coverage."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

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
