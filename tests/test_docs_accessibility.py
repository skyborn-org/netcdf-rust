"""Static accessibility checks for documentation topbar controls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_build_docs():
    spec = importlib.util.spec_from_file_location("build_docs", REPO_ROOT / "tools" / "build_docs.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_static_docs_accessibility_passes_on_repo_docs() -> None:
    build_docs = _load_build_docs()
    build_docs._validate_static_docs_a11y(REPO_ROOT / "docs")


def test_static_docs_accessibility_rejects_missing_i18n_aria(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" aria-label="Toggle high contrast mode">'
        '<span aria-hidden="true">◐</span></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text("var I18N = { en: {}, zh: {} };", encoding="utf-8")
    with pytest.raises(ValueError, match="must define data-i18n-aria"):
        build_docs._validate_static_docs_a11y(tmp_path)


def test_static_docs_accessibility_rejects_label_in_name_mismatch(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" '
        'aria-label="Toggle high contrast mode" data-i18n-aria="aria.contrastToggle">'
        '<span aria-hidden="true">HC</span></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "var I18N = { en: { 'aria.contrastToggle': 'Toggle high contrast mode' }, "
        "zh: { 'aria.contrastToggle': '切换高对比度模式' } };",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Label in Name"):
        build_docs._validate_static_docs_a11y(tmp_path)


def test_static_docs_accessibility_rejects_missing_zh_translation(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" '
        'aria-label="Toggle high contrast mode" data-i18n-aria="aria.contrastToggle">'
        '<svg aria-hidden="true" focusable="false"></svg></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "var I18N = { en: { 'aria.contrastToggle': 'Toggle high contrast mode' }, zh: {} };",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"missing I18N\.zh\['aria\.contrastToggle'\]"):
        build_docs._validate_static_docs_a11y(tmp_path)
