#!/usr/bin/env python3
"""Verify shared docs/tokens.css WCAG contrast ratios and cross-repo sync."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
TOKENS_PATH = DOCS_DIR / "tokens.css"

# Canonical SHA-256 of the synced docs/tokens.css shared by gribx, netcdf-rust, and regionmaskx.
EXPECTED_TOKENS_SHA256 = "3c42c222903f59b3efbd535e8b49f76be3063685cb585f4e29fe39f759a6cf4d"

SIBLING_REPOS = ("gribx", "netcdf-rust", "regionmaskx")

RGB = tuple[float, float, float]
RGBA = tuple[float, float, float, float]

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_RGBA_RE = re.compile(r"^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$")
_DECL_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _parse_color(value: str) -> RGBA:
    text = value.strip()
    m_hex = _HEX_RE.match(text)
    if m_hex:
        h = m_hex.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)
    m_rgba = _RGBA_RE.match(text)
    if m_rgba:
        r = float(m_rgba.group(1)) / 255.0
        g = float(m_rgba.group(2)) / 255.0
        b = float(m_rgba.group(3)) / 255.0
        a = float(m_rgba.group(4)) if m_rgba.group(4) is not None else 1.0
        return (r, g, b, a)
    raise ValueError(f"Unsupported color syntax: {value!r}")


def _composite(fg: RGBA, bg: RGB) -> RGB:
    a = fg[3]
    return (
        fg[0] * a + bg[0] * (1.0 - a),
        fg[1] * a + bg[1] * (1.0 - a),
        fg[2] * a + bg[2] * (1.0 - a),
    )


def _linearize(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _luminance(rgb: RGB) -> float:
    return 0.2126 * _linearize(rgb[0]) + 0.7152 * _linearize(rgb[1]) + 0.0722 * _linearize(rgb[2])


def contrast_ratio(fg_str: str, bg_str: str, *, base_bg: str | None = None) -> float:
    """Compute WCAG 2.2 contrast ratio between foreground and background CSS colors."""
    bg_rgba = _parse_color(bg_str)
    if bg_rgba[3] < 1.0:
        if base_bg is None:
            raise ValueError(f"Translucent background {bg_str!r} requires base_bg")
        base_rgba = _parse_color(base_bg)
        bg_rgb = _composite(bg_rgba, (base_rgba[0], base_rgba[1], base_rgba[2]))
    else:
        bg_rgb = (bg_rgba[0], bg_rgba[1], bg_rgba[2])

    fg_rgb = _composite(_parse_color(fg_str), bg_rgb)
    l1 = _luminance(fg_rgb)
    l2 = _luminance(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _parse_css_blocks(css_text: str) -> list[tuple[str | None, str, dict[str, str]]]:
    """Return list of (media_query, selector, {var_name: value}) from a CSS stylesheet."""
    clean = _COMMENT_RE.sub("", css_text)
    blocks: list[tuple[str | None, str, dict[str, str]]] = []

    def _extract_rules(text: str, media: str | None) -> None:
        pos = 0
        length = len(text)
        while pos < length:
            brace = text.find("{", pos)
            if brace == -1:
                break
            header = " ".join(text[pos:brace].split())
            depth = 0
            end = brace
            while end < length:
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            body = text[brace + 1 : end]
            pos = end + 1
            if header.startswith("@media"):
                _extract_rules(body, header)
            else:
                decls = {m.group(1): m.group(2).strip() for m in _DECL_RE.finditer(body)}
                if decls:
                    blocks.append((media, header, decls))

    _extract_rules(clean, None)
    return blocks


def _resolve_tokens(
    blocks: list[tuple[str | None, str, dict[str, str]]],
    *,
    theme: str,
    brand: str,
    high_contrast: bool,
    via_media: bool = False,
) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for media, selector, decls in blocks:
        selectors = [s.strip() for s in selector.split(",")]
        matched = False
        if media is None:
            for sel in selectors:
                if theme == "light" and sel in {":root", '[data-theme="light"]'}:
                    matched = True
                elif theme == "dark" and sel == '[data-theme="dark"]':
                    matched = True
                elif theme == "light" and sel in {
                    f'[data-brand="{brand}"]',
                    f'[data-theme="light"][data-brand="{brand}"]',
                }:
                    matched = True
                elif theme == "dark" and sel == f'[data-theme="dark"][data-brand="{brand}"]':
                    matched = True
                elif high_contrast and not via_media:
                    if theme == "light" and sel in {
                        ':root[data-contrast="high"]',
                        '[data-theme="light"][data-contrast="high"]',
                        '[data-theme="light"][data-brand][data-contrast="high"]',
                    }:
                        matched = True
                    elif theme == "dark" and sel in {
                        '[data-theme="dark"][data-contrast="high"]',
                        '[data-theme="dark"][data-brand][data-contrast="high"]',
                    }:
                        matched = True
        elif via_media and high_contrast and "prefers-contrast: more" in media:
            for sel in selectors:
                if theme == "light" and (
                    ':root:not([data-contrast="standard"])' in sel
                    or '[data-theme="light"]:not([data-contrast="standard"])' in sel
                ):
                    matched = True
                elif theme == "dark" and '[data-theme="dark"]:not([data-contrast="standard"])' in sel:
                    matched = True
        if matched:
            tokens.update(decls)
    return tokens


def _check_palette(label: str, tokens: dict[str, str], min_ratio: float) -> list[str]:
    failures: list[str] = []
    surface_checks: list[tuple[str, str]] = [
        ("--ink", "--bg"),
        ("--ink", "--bg-raised"),
        ("--ink-strong", "--bg"),
        ("--muted", "--bg"),
        ("--muted", "--bg-raised"),
        ("--faint", "--bg"),
        ("--faint", "--bg-raised"),
        ("--accent-ink", "--bg"),
        ("--accent-ink", "--bg-raised"),
        ("--app-ink", "--bg"),
        ("--app-ink", "--bg-raised"),
        ("--teal", "--bg"),
        ("--teal", "--bg-raised"),
        ("--emerald", "--bg"),
        ("--emerald", "--bg-raised"),
        ("--syn-kw", "--bg-raised"),
        ("--syn-fn", "--bg-raised"),
        ("--syn-str", "--bg-raised"),
        ("--syn-cmt", "--bg"),
        ("--syn-cmt", "--bg-raised"),
        ("--invert-fg", "--invert-bg"),
        ("--invert-accent", "--invert-bg"),
    ]
    for fg_key, bg_key in surface_checks:
        ratio = contrast_ratio(tokens[fg_key], tokens[bg_key])
        if ratio < min_ratio:
            failures.append(
                f"{label}: {fg_key} ({tokens[fg_key]}) on {bg_key} ({tokens[bg_key]}) = "
                f"{ratio:.2f}:1 < {min_ratio:.1f}:1"
            )

    chip_checks: list[tuple[str, str]] = [
        ("--st-implemented", "--st-implemented-bg"),
        ("--st-in_progress", "--st-in_progress-bg"),
        ("--st-planned_issue", "--st-planned_issue-bg"),
        ("--st-candidate", "--st-candidate-bg"),
        ("--st-companion", "--st-companion-bg"),
    ]
    for fg_key, bg_key in chip_checks:
        ratio = contrast_ratio(tokens[fg_key], tokens[bg_key], base_bg=tokens["--bg-raised"])
        if ratio < min_ratio:
            failures.append(
                f"{label}: {fg_key} ({tokens[fg_key]}) on {bg_key} ({tokens[bg_key]}) = "
                f"{ratio:.2f}:1 < {min_ratio:.1f}:1"
            )
    return failures


def _check_docs_integration() -> list[str]:
    failures: list[str] = []
    repo_name = REPO_ROOT.name

    # Verify styles.css and atlas.html have no duplicated theme color token blocks.
    for rel in ("styles.css", "atlas.html"):
        text = (DOCS_DIR / rel).read_text(encoding="utf-8")
        if re.search(r"\[data-theme=\"dark\"\]\s*\{[^}]*--faint\s*:", text, re.DOTALL):
            failures.append(f'docs/{rel}: duplicated [data-theme="dark"] color token block found')
        if re.search(r"\[data-theme=\"light\"\]\s*\{[^}]*--faint\s*:", text, re.DOTALL):
            failures.append(f'docs/{rel}: duplicated [data-theme="light"] color token block found')

    # Verify index.html and atlas.html link tokens.css before styles and include contrast-toggle.
    for rel in ("index.html", "atlas.html"):
        text = (DOCS_DIR / rel).read_text(encoding="utf-8")
        tokens_pos = text.find('href="tokens.css"')
        if tokens_pos == -1:
            failures.append(f'docs/{rel}: missing <link rel="stylesheet" href="tokens.css" />')
        else:
            style_marker = 'href="styles.css' if rel == "index.html" else "<style>"
            style_pos = text.find(style_marker)
            if style_pos != -1 and tokens_pos > style_pos:
                failures.append(f"docs/{rel}: tokens.css must be loaded before {style_marker}")
        if f'data-brand="{repo_name}"' not in text:
            failures.append(f'docs/{rel}: missing data-brand="{repo_name}" on <html>')
        if 'id="contrast-toggle"' not in text or 'aria-pressed="' not in text:
            failures.append(f"docs/{rel}: missing #contrast-toggle button with aria-pressed")

    # Verify atlas.html removes opacity: 0.72 from .pill-cnt and uses --invert-accent.
    atlas_text = (DOCS_DIR / "atlas.html").read_text(encoding="utf-8")
    if "opacity: 0.72" in atlas_text:
        failures.append("docs/atlas.html: found disallowed opacity: 0.72 on .pill-cnt")
    if "var(--invert-accent)" not in atlas_text:
        failures.append("docs/atlas.html: active wing-tab__code must use var(--invert-accent)")

    return failures


def _check_tokens_sync() -> list[str]:
    failures: list[str] = []
    raw = TOKENS_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != EXPECTED_TOKENS_SHA256:
        failures.append(
            f"docs/tokens.css SHA-256 mismatch: {actual_sha} != {EXPECTED_TOKENS_SHA256} "
            "(sync docs/tokens.css across gribx, netcdf-rust, and regionmaskx and update hash)"
        )
    workspace_parent = REPO_ROOT.parent
    for sibling in SIBLING_REPOS:
        sib_tokens = workspace_parent / sibling / "docs" / "tokens.css"
        if sib_tokens.is_file() and sib_tokens.read_bytes() != raw:
            failures.append(f"docs/tokens.css differs from sibling ../{sibling}/docs/tokens.css")
    return failures


def main() -> int:
    if not TOKENS_PATH.is_file():
        print(f"ERROR: missing {TOKENS_PATH}", file=sys.stderr)
        return 1

    css_text = TOKENS_PATH.read_text(encoding="utf-8")
    blocks = _parse_css_blocks(css_text)

    failures: list[str] = []
    for brand in SIBLING_REPOS:
        for theme in ("light", "dark"):
            aa_tokens = _resolve_tokens(blocks, theme=theme, brand=brand, high_contrast=False)
            failures.extend(_check_palette(f"{brand}/{theme}/AA", aa_tokens, 4.5))
            hc_tokens = _resolve_tokens(blocks, theme=theme, brand=brand, high_contrast=True)
            failures.extend(_check_palette(f"{brand}/{theme}/HC-attr", hc_tokens, 7.0))
            hc_media = _resolve_tokens(blocks, theme=theme, brand=brand, high_contrast=True, via_media=True)
            failures.extend(_check_palette(f"{brand}/{theme}/HC-media", hc_media, 7.0))

    failures.extend(_check_docs_integration())
    failures.extend(_check_tokens_sync())

    if failures:
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: docs/tokens.css verified (AA >= 4.5:1, HC >= 7.0:1 across {len(SIBLING_REPOS)} brands, "
        f"sha256={EXPECTED_TOKENS_SHA256[:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
