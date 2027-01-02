"""Offline unit tests for tools/fast_verify.py diff-aware CI routing."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_fast_verify():
    path = REPO_ROOT / "tools" / "fast_verify.py"
    spec = importlib.util.spec_from_file_location("fast_verify", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fast_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


fast_verify = _load_fast_verify()


def test_docs_and_metadata_files_skip_heavy_jobs() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "docs/index.md",
            "README.md",
            "CHANGELOG.md",
            "AGENTS.md",
            "CONTRIBUTING.md",
            "LICENSE",
            "NOTICE",
            "CITATION.cff",
            ".readthedocs.yaml",
            ".github/dependabot.yml",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
            "fuzz/README.md",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.standalone_c_abi
    assert not plan.standalone_wasm
    assert not plan.python_test
    assert not plan.oracle_parity
    assert not plan.regression_gate
    assert not plan.free_threaded_test
    assert plan.docs_build

    meta_plan = fast_verify.build_verification_plan(
        ["LICENSE", "NOTICE", ".github/ISSUE_TEMPLATE/bug_report.yml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert meta_plan.tier == "docs"
    assert not meta_plan.docs_build

    build_docs_plan = fast_verify.build_verification_plan(
        ["tools/build_docs.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert build_docs_plan.docs_build
    assert build_docs_plan.tier == "docs"
    assert not build_docs_plan.python_test


@pytest.mark.parametrize("script_path", ["tools/build_docs.py", "tools/check_contrast.py"])
@pytest.mark.parametrize("event_name", ["pull_request", "push"])
def test_docs_helper_scripts_skip_python_and_trigger_docs_build(
    script_path: str,
    event_name: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [script_path],
        event_name=event_name,
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.standalone_c_abi
    assert not plan.standalone_wasm
    assert not plan.type_check
    assert not plan.python_test
    assert not plan.oracle_parity
    assert not plan.regression_gate
    assert not plan.free_threaded_test
    assert plan.docs_build


def test_ci_workflow_gates_macos_verify_and_cancels_stale_pushes() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'cron: "27 3 * * *"' in ci_text
    assert (
        "cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}"
        in (ci_text)
    )
    macos_section = ci_text.split("  macos-verify:\n", 1)[1].split("  oracle-parity:\n", 1)[0]
    assert "github.event_name == 'schedule'" in macos_section
    assert "github.event_name == 'workflow_dispatch' && inputs.full_matrix" in macos_section
    assert (
        "github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'full-ci')"
        in (macos_section)
    )
    assert "continue-on-error" not in macos_section
    assert 'check_job "macos-verify" "conditional" "$RESULT_MACOS_VERIFY"' in ci_text


def test_python_only_edits_route_to_linux_fast_tier() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "src/netcdfrust/dataset.py",
            "tests/test_fast_verify.py",
            "tools/check_ci_guardrails.py",
            ".github/workflows/build-wheels.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.standalone_c_abi
    assert not plan.standalone_wasm
    assert plan.python_test
    assert plan.oracle_parity
    assert plan.regression_gate
    assert plan.free_threaded_test
    assert plan.docs_build
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_crate_dependency_closure_routes_downstream_crates_and_python() -> None:
    cdl_plan = fast_verify.build_verification_plan(
        ["rust/netcdf-cdl/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert cdl_plan.tier == "L2"
    assert cdl_plan.rust_quality
    assert cdl_plan.rust_test
    assert cdl_plan.rust_crates == ("netcdf-cdl",)
    assert cdl_plan.rust_test_args == "-p netcdf-cdl"
    assert not cdl_plan.standalone_c_abi
    assert cdl_plan.standalone_wasm
    assert cdl_plan.python_test
    assert cdl_plan.oracle_parity
    assert cdl_plan.regression_gate
    assert cdl_plan.free_threaded_test
    assert not cdl_plan.docs_build

    writer_plan = fast_verify.build_verification_plan(
        ["rust/netcdf-writer/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert writer_plan.rust_crates == ("netcdf-cdl", "netcdf-ops", "netcdf-writer")
    assert writer_plan.standalone_c_abi
    assert writer_plan.standalone_wasm
    assert writer_plan.python_test
    assert writer_plan.oracle_parity

    c_abi_plan = fast_verify.build_verification_plan(
        ["rust/netcdf-c-abi/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert c_abi_plan.tier == "L2"
    assert c_abi_plan.rust_quality
    assert c_abi_plan.rust_test
    assert c_abi_plan.rust_crates == ()
    assert c_abi_plan.rust_test_args == ""
    assert c_abi_plan.standalone_c_abi
    assert not c_abi_plan.standalone_wasm
    assert not c_abi_plan.python_test

    core_plan = fast_verify.build_verification_plan(
        ["rust/io-guard/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert "hdf5-reader" in core_plan.rust_crates
    assert "netcdf-planner" in core_plan.rust_crates
    assert "netcdf-writer" in core_plan.rust_crates
    assert core_plan.standalone_c_abi
    assert core_plan.standalone_wasm


def test_fuzz_only_edits_run_rust_quality_only() -> None:
    plan = fast_verify.build_verification_plan(
        ["fuzz/fuzz_targets/fuzz_stateful_diff_writer.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert not plan.rust_test
    assert not plan.python_test


@pytest.mark.parametrize(
    ("changed_path", "expect_docs_build"),
    [
        ("tools/fast_verify.py", True),
        ("pyproject.toml", True),
        ("tools/check_contrast.py", True),
        ("tools/check_wcag_contrast.py", True),
        ("mkdocs.yml", True),
        ("tools/check_ci_guardrails.py", False),
        ("tests/test_fast_verify.py", False),
        ("LICENSE", False),
    ],
)
def test_docs_build_trigger_and_skip_paths(changed_path: str, expect_docs_build: bool) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.docs_build is expect_docs_build


def test_full_ci_triggers_on_label_push_and_schedule() -> None:
    labeled = fast_verify.build_verification_plan(
        ["src/netcdfrust/dataset.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert labeled.full_ci
    assert labeled.use_full_matrix
    assert labeled.rust_quality
    assert labeled.rust_test
    assert labeled.standalone_c_abi
    assert labeled.standalone_wasm
    assert labeled.docs_build
    assert labeled.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert labeled.python_matrix == fast_verify.FULL_PYTHON_MATRIX
    assert labeled.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert {entry["os"] for entry in labeled.python_matrix} == {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "windows-latest",
    }

    pushed = fast_verify.build_verification_plan(
        ["rust/netcdf-cdl/src/lib.rs"],
        event_name="push",
        repo_private=False,
        input_full_matrix=True,
    )
    assert pushed.full_ci
    assert pushed.use_full_matrix
    assert pushed.docs_build
    assert pushed.rust_crates == fast_verify.PURE_RUST_CRATES
    assert pushed.rust_test_args == "--workspace --exclude netcdf-rust-py"
    assert pushed.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert pushed.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert pushed.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    scheduled = fast_verify.build_verification_plan(
        [],
        event_name="schedule",
        repo_private=False,
        input_full_matrix=False,
    )
    assert scheduled.full_ci
    assert scheduled.use_full_matrix
    assert scheduled.rust_test
    assert scheduled.standalone_c_abi
    assert scheduled.standalone_wasm
    assert scheduled.docs_build

    dispatched = fast_verify.build_verification_plan(
        ["rust/netcdf-cdl/src/lib.rs"],
        event_name="workflow_dispatch",
        repo_private=False,
        input_full_matrix=False,
    )
    assert dispatched.docs_build
    assert scheduled.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert scheduled.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert scheduled.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    private_push = fast_verify.build_verification_plan(
        ["rust/netcdf-rust-py/src/lib.rs"],
        event_name="push",
        repo_private=True,
        input_full_matrix=False,
    )
    assert private_push.full_ci
    assert not private_push.use_full_matrix
    assert private_push.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert private_push.python_matrix == fast_verify.FAST_PYTHON_MATRIX

    private_dispatch = fast_verify.build_verification_plan(
        [],
        event_name="workflow_dispatch",
        repo_private=True,
        input_full_matrix=True,
    )
    assert private_dispatch.full_ci
    assert private_dispatch.use_full_matrix
    assert private_dispatch.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert private_dispatch.python_matrix == fast_verify.FULL_PYTHON_MATRIX


def test_ci_plan_writes_expected_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(out_file),
            "--files",
            "src/netcdfrust/dataset.py",
        ]
    )
    assert rc == 0
    raw = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines())
    assert raw["tier"] == "L1"
    assert raw["rust_quality"] == "false"
    assert raw["rust_test"] == "false"
    assert raw["python_test"] == "true"
    assert raw["oracle_parity"] == "true"
    assert raw["regression_gate"] == "true"
    assert raw["free_threaded_test"] == "true"
    assert raw["docs_build"] == "true"
    assert raw["full_ci"] == "false"
    assert raw["use_full_matrix"] == "false"
    assert json.loads(raw["rust_os_matrix"]) == ["ubuntu-24.04"]
    assert json.loads(raw["python_matrix"]) == [{"os": "ubuntu-24.04", "python-version": "3.12"}]


def test_hygiene_and_rust_quality_commands_match_ci() -> None:
    hygiene_cmds = [
        spec.format_display()
        for spec in fast_verify.build_hygiene_commands(
            base_ref="",
            include_actionlint=True,
            require_actionlint=True,
        )
    ]
    assert any("ruff check --no-cache src tests tools benchmarks" in cmd for cmd in hygiene_cmds)
    assert any("ruff format --check --no-cache src tests tools benchmarks" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.10" in cmd and "src/netcdfrust src/netcdfx" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.12" in cmd and "src/netcdfrust src/netcdfx" in cmd for cmd in hygiene_cmds)
    assert any(cmd == "actionlint" for cmd in hygiene_cmds)
    assert any(
        "tools/check_ci_guardrails.py" in cmd and "--cpd --cpd-threshold 0.2 --jscpd" in cmd
        for cmd in hygiene_cmds
    )

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any("cd fuzz && cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any("cd rust/netcdf-c-abi && cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any("cd rust/netcdf-wasm && cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any("--target wasm32-unknown-unknown" in cmd for cmd in rust_cmds)
    assert any("--manifest-path fuzz/Cargo.toml --bins" in cmd for cmd in rust_cmds)


def test_command_spec_format_display_uses_posix_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    win_root = pathlib.PureWindowsPath("C:/repo")
    monkeypatch.setattr(fast_verify, "REPO_ROOT", win_root)

    nested_spec = fast_verify.CommandSpec(
        argv=("cargo", "fmt", "--all", "--", "--check"),
        cwd=win_root / "rust" / "netcdf-c-abi",
    )
    assert nested_spec.format_display() == "(cd rust/netcdf-c-abi && cargo fmt --all -- --check)"

    external_spec = fast_verify.CommandSpec(
        argv=("cargo", "check"),
        cwd=pathlib.PureWindowsPath("D:/external/crate"),
    )
    assert external_spec.format_display() == "(cd D:/external/crate && cargo check)"

    spaced_spec = fast_verify.CommandSpec(
        argv=("cargo", "test"),
        cwd=win_root / "my crate" / "sub dir",
    )
    assert spaced_spec.format_display() == "(cd 'my crate/sub dir' && cargo test)"

    root_spec = fast_verify.CommandSpec(
        argv=("cargo", "test"),
        cwd=win_root,
    )
    assert root_spec.format_display() == "cargo test"


@pytest.mark.parametrize(
    ("changed_path", "expect_contrast", "expect_tier"),
    [
        ("docs/tokens.css", True, "docs"),
        ("docs/index.html", True, "docs"),
        ("tools/check_contrast.py", True, "docs"),
        ("tools/check_wcag_contrast.py", True, "L1"),
        ("src/netcdfrust/dataset.py", True, "L1"),
        ("src/netcdfrust/compat.py", True, "L1"),
        ("src/netcdfrust/compat_h5py.py", True, "L1"),
        ("tools/fast_verify.py", True, "L2"),
        ("README.md", False, "docs"),
        ("tests/test_fast_verify.py", False, "L1"),
        ("rust/netcdf-cdl/src/lib.rs", False, "L2"),
    ],
)
def test_contrast_check_routing_and_local_commands(
    changed_path: str,
    expect_contrast: bool,
    expect_tier: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == expect_tier
    assert plan.contrast_check is expect_contrast
    assert plan.to_dict()["contrast_check"] is expect_contrast
    assert "contrast_check" not in plan.to_github_outputs()

    commands = fast_verify.build_local_commands(
        plan,
        base_ref="",
        skip_rust=True,
        run_pytest=False,
    )
    contrast_cmd = [sys.executable, "-B", "tools/check_contrast.py"]
    assert (contrast_cmd in commands) is expect_contrast
    if expect_tier == "docs":
        assert commands == ([contrast_cmd] if expect_contrast else [])


def test_empty_changed_files_fallback_enables_contrast_check() -> None:
    plan = fast_verify.build_verification_plan(
        [],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.contrast_check is True
    commands = fast_verify.build_local_commands(plan, base_ref="", skip_rust=True, run_pytest=False)
    assert [sys.executable, "-B", "tools/check_contrast.py"] in commands
