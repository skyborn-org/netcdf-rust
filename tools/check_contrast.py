#!/usr/bin/env python3
"""Verify WCAG 2.2 AA and AAA high-contrast color tokens for docs and atlas.

Checks:
- Repo-local ``docs/tokens.css`` custom property pairs across Light AA (>= 4.5:1),
  Dark AA (>= 4.5:1), Light High-Contrast AAA (>= 7.0:1), and Dark High-Contrast
  AAA (>= 7.0:1) for both explicit ``[data-contrast="high"]`` attributes and
  ``@media (prefers-contrast: more)``.
- Text, syntax, and dynamically discovered ``--st-*`` status chip tokens over
  ``--bg``, ``--bg-raised``, and ``--bg-sunken``, plus inverted surfaces and
  interactive button/badge fill pairs (``--app``, ``--teal``, ``--st-candidate``).
- Scoped CSS guardrails in ``docs/styles.css`` and ``docs/atlas.html`` (no
  duplicated theme blocks, no hardcoded white button text over adaptive fills,
  no ``opacity < 1`` on ``.ruler-anchor`` or contrast-checked text token rules,
  ``#contrast-toggle`` active/hover specificity, ``.wing-tab.is-active
  .wing-tab__code``, ``.pill-btn .pill-cnt``) and cross-page ``localStorage``
  contrast key consistency.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

NORMAL_TEXT_MIN_RATIO = 4.5
HIGH_CONTRAST_MIN_RATIO = 7.0
FOCUS_RING_MIN_RATIO = 3.0
NON_TEXT_MIN_RATIO = 3.0

RGBA = tuple[float, float, float, float]
RGB = tuple[float, float, float]

HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
RGBA_RE = re.compile(r"^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$")
TOKEN_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
PROP_RE = re.compile(r"([a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
CSS_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
RULER_ANCHOR_SEL_RE = re.compile(r"\.ruler-anchor(?![a-zA-Z0-9_-])")
OPACITY_DECL_RE = re.compile(r"(?:^|[\s;])opacity\s*:\s*([^;]+)", re.IGNORECASE)
COLOR_TOKEN_RE = re.compile(r"(?:^|[\s;])color\s*:\s*var\(\s*(--[a-zA-Z0-9_-]+)\b")
COLOR_DECL_RE = re.compile(r"(?:^|[\s;])color\s*:\s*([^;]+)", re.IGNORECASE)
CONTROL_BORDER_TOKEN_RE = re.compile(
    r"(?:^|[\s;])border(?:-(?:top|right|bottom|left))?(?:-color)?\s*:[^;]*var\(\s*(--line(?:-strong)?)(?![a-zA-Z0-9_-])",
    re.IGNORECASE,
)
CONTRAST_STORAGE_KEY_RE = re.compile(
    r"localStorage\.(?:getItem|setItem)\(\s*['\"]([^'\"]*contrast[^'\"]*)['\"]"
)

MKDOCS_LIGHT_SURFACES: tuple[tuple[str, RGB], ...] = (
    ("#ffffff", (255.0, 255.0, 255.0)),
    ("#f5f5f5", (245.0, 245.0, 245.0)),
)
MKDOCS_DARK_SURFACES: tuple[tuple[str, RGB], ...] = (
    ("#1e2129", (30.0, 33.0, 41.0)),
    ("#272a35", (39.0, 42.0, 53.0)),
)
MKDOCS_FOOTER_BG: RGB = (23.0, 23.0, 23.0)
WHITE_RGB: RGB = (255.0, 255.0, 255.0)

NAMED_COLORS: dict[str, RGBA] = {
    "black": (0.0, 0.0, 0.0, 1.0),
    "white": (255.0, 255.0, 255.0, 1.0),
}

SURFACES = (
    "--bg",
    "--bg-raised",
    "--bg-sunken",
)

SURFACE_TEXT_TOKENS = (
    "--ink",
    "--ink-strong",
    "--muted",
    "--faint",
    "--accent-ink",
    "--app-ink",
    "--teal",
    "--emerald",
    "--danger",
    "--syn-kw",
    "--syn-fn",
    "--syn-str",
    "--syn-cmt",
)

INVERT_TEXT_TOKENS = (
    "--invert-fg",
    "--invert-accent",
)

BUTTON_FILL_PAIRS = (
    ("--on-app", "--app"),
    ("--on-accent", "--teal"),
    ("--on-accent", "--st-candidate"),
)

CONTROL_BORDER_TOKENS = ("--line-control",)

AUDITED_CONTROL_SELECTORS = frozenset(
    {
        ".tool-btn",
        ".invert-block",
        ".code-tab",
        ".copy-btn",
        ".pill-btn",
        ".origin-select",
        ".search-input",
        ".wing-tab",
        ".zoom-btn",
        ".drawer-close",
        ".code-copy",
        ".rel-chip",
        ".btn-block",
        ".wish-rm",
    }
)


@dataclass(frozen=True)
class ContrastFailure:
    source: str
    label: str
    ratio: float
    minimum: float
    detail: str


def parse_color(value: str) -> RGBA | None:
    """Parse a CSS hex, rgb()/rgba(), or supported named color into (r, g, b, a)."""
    cleaned = value.strip()
    named = NAMED_COLORS.get(cleaned.lower())
    if named is not None:
        return named

    hex_match = HEX_RE.match(cleaned)
    if hex_match:
        digits = hex_match.group(1)
        if len(digits) == 3:
            r = int(digits[0] * 2, 16)
            g = int(digits[1] * 2, 16)
            b = int(digits[2] * 2, 16)
        else:
            r = int(digits[0:2], 16)
            g = int(digits[2:4], 16)
            b = int(digits[4:6], 16)
        return (float(r), float(g), float(b), 1.0)

    rgba_match = RGBA_RE.match(cleaned)
    if rgba_match:
        r_f = float(rgba_match.group(1))
        g_f = float(rgba_match.group(2))
        b_f = float(rgba_match.group(3))
        a_f = float(rgba_match.group(4)) if rgba_match.group(4) is not None else 1.0
        return (r_f, g_f, b_f, a_f)

    return None


def composite(fg: RGBA, bg: RGB) -> RGB:
    """Alpha-composite foreground RGBA over an opaque RGB background."""
    alpha = max(0.0, min(1.0, fg[3]))
    return (
        fg[0] * alpha + bg[0] * (1.0 - alpha),
        fg[1] * alpha + bg[1] * (1.0 - alpha),
        fg[2] * alpha + bg[2] * (1.0 - alpha),
    )


def relative_luminance(rgb: RGB) -> float:
    """Compute WCAG 2.2 relative luminance for an 8-bit sRGB color."""

    def linearize(channel: float) -> float:
        srgb = channel / 255.0
        if srgb <= 0.04045:
            return srgb / 12.92
        return float(((srgb + 0.055) / 1.055) ** 2.4)

    return 0.2126 * linearize(rgb[0]) + 0.7152 * linearize(rgb[1]) + 0.0722 * linearize(rgb[2])


def contrast_ratio(fg: RGB, bg: RGB) -> float:
    """Compute WCAG 2.2 contrast ratio between two opaque RGB colors."""
    lum1 = relative_luminance(fg)
    lum2 = relative_luminance(bg)
    hi = max(lum1, lum2)
    lo = min(lum1, lum2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_css_blocks(css_text: str) -> list[tuple[str | None, str, dict[str, str]]]:
    """Return list of (media_query, selector, {var_name: value}) from CSS text."""
    clean = COMMENT_RE.sub("", css_text)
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
                decls = {m.group(1): m.group(2).strip() for m in TOKEN_RE.finditer(body)}
                if decls:
                    blocks.append((media, header, decls))

    _extract_rules(clean, None)
    return blocks


def _selector_matches_mode(
    selector: str,
    *,
    media: str | None,
    theme: str,
    high_contrast: bool,
    via_media: bool,
) -> bool:
    if media is None:
        if selector == ":root":
            return True
        if theme == "light" and selector == '[data-theme="light"]':
            return True
        if theme == "dark" and selector == '[data-theme="dark"]':
            return True
        if high_contrast and not via_media:
            if selector == ':root[data-contrast="high"]':
                return True
            if theme == "light" and selector == '[data-theme="light"][data-contrast="high"]':
                return True
            if theme == "dark" and selector == '[data-theme="dark"][data-contrast="high"]':
                return True
        return False

    if via_media and high_contrast and "prefers-contrast: more" in media:
        if selector == ':root:not([data-contrast="standard"])':
            return True
        if theme == "light" and selector == '[data-theme="light"]:not([data-contrast="standard"])':
            return True
        if theme == "dark" and selector == '[data-theme="dark"]:not([data-contrast="standard"])':
            return True
    return False


def _resolve_mode_tokens(
    blocks: list[tuple[str | None, str, dict[str, str]]],
    *,
    theme: str,
    high_contrast: bool,
    via_media: bool = False,
) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for media, selector_group, decls in blocks:
        selectors = [s.strip() for s in selector_group.split(",")]
        if any(
            _selector_matches_mode(
                sel,
                media=media,
                theme=theme,
                high_contrast=high_contrast,
                via_media=via_media,
            )
            for sel in selectors
        ):
            tokens.update(decls)
    return tokens


def _collect_status_chip_pairs(tokens: dict[str, str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for name in sorted(tokens):
        if name.startswith("--st-") and not name.endswith("-bg"):
            bg_name = f"{name}-bg"
            if bg_name in tokens:
                pairs.append((name, bg_name))
    return pairs


def _check_palette(
    source: str,
    mode_label: str,
    tokens: dict[str, str],
    min_ratio: float,
    *,
    non_text_min_ratio: float = NON_TEXT_MIN_RATIO,
    require_button_tokens: bool = True,
) -> list[ContrastFailure]:
    failures: list[ContrastFailure] = []
    if not tokens:
        return [
            ContrastFailure(
                source=source,
                label=f"[{mode_label}] palette",
                ratio=0.0,
                minimum=min_ratio,
                detail="No CSS custom property tokens resolved for mode",
            )
        ]

    surfaces: list[tuple[str, RGB]] = []
    for surf_name in SURFACES:
        raw_surf = tokens.get(surf_name)
        if raw_surf is None:
            continue
        parsed = parse_color(raw_surf)
        if parsed is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {surf_name}",
                    ratio=0.0,
                    minimum=min_ratio,
                    detail=f"Unparseable surface color {raw_surf!r}",
                )
            )
            continue
        surfaces.append((surf_name, (parsed[0], parsed[1], parsed[2])))

    if not surfaces:
        return [
            ContrastFailure(
                source=source,
                label=f"[{mode_label}] surfaces",
                ratio=0.0,
                minimum=min_ratio,
                detail="Missing --bg / --bg-raised / --bg-sunken tokens",
            )
        ]

    for tok in SURFACE_TEXT_TOKENS:
        raw_fg = tokens.get(tok)
        if raw_fg is None:
            continue
        fg_rgba = parse_color(raw_fg)
        if fg_rgba is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {tok}",
                    ratio=0.0,
                    minimum=min_ratio,
                    detail=f"Unparseable foreground color {raw_fg!r}",
                )
            )
            continue
        for surf_name, surf_rgb in surfaces:
            eff_fg = composite(fg_rgba, surf_rgb)
            ratio = contrast_ratio(eff_fg, surf_rgb)
            if ratio < min_ratio:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode_label}] {tok} on {surf_name}",
                        ratio=ratio,
                        minimum=min_ratio,
                        detail=f"{raw_fg} on {tokens[surf_name]}",
                    )
                )

    invert_bg_raw = tokens.get("--invert-bg")
    if invert_bg_raw is not None:
        inv_parsed = parse_color(invert_bg_raw)
        if inv_parsed is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] --invert-bg",
                    ratio=0.0,
                    minimum=min_ratio,
                    detail=f"Unparseable inverted background {invert_bg_raw!r}",
                )
            )
        else:
            inv_bg_rgb: RGB = (inv_parsed[0], inv_parsed[1], inv_parsed[2])
            for tok in INVERT_TEXT_TOKENS:
                raw_fg = tokens.get(tok)
                if raw_fg is None:
                    continue
                fg_rgba = parse_color(raw_fg)
                if fg_rgba is None:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f"[{mode_label}] {tok}",
                            ratio=0.0,
                            minimum=min_ratio,
                            detail=f"Unparseable foreground color {raw_fg!r}",
                        )
                    )
                    continue
                eff_fg = composite(fg_rgba, inv_bg_rgb)
                ratio = contrast_ratio(eff_fg, inv_bg_rgb)
                if ratio < min_ratio:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f"[{mode_label}] {tok} on --invert-bg",
                            ratio=ratio,
                            minimum=min_ratio,
                            detail=f"{raw_fg} on {invert_bg_raw}",
                        )
                    )

    for fg_tok, bg_tok in _collect_status_chip_pairs(tokens):
        raw_fg = tokens.get(fg_tok)
        raw_chip_bg = tokens.get(bg_tok)
        if raw_fg is None or raw_chip_bg is None:
            continue
        fg_rgba = parse_color(raw_fg)
        chip_rgba = parse_color(raw_chip_bg)
        if fg_rgba is None or chip_rgba is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {fg_tok} on {bg_tok}",
                    ratio=0.0,
                    minimum=min_ratio,
                    detail=f"Unparseable status chip colors {raw_fg!r} / {raw_chip_bg!r}",
                )
            )
            continue
        for surf_name, surf_rgb in surfaces:
            chip_rgb = composite(chip_rgba, surf_rgb)
            eff_fg = composite(fg_rgba, chip_rgb)
            ratio = contrast_ratio(eff_fg, chip_rgb)
            if ratio < min_ratio:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode_label}] {fg_tok} on {bg_tok} over {surf_name}",
                        ratio=ratio,
                        minimum=min_ratio,
                        detail=f"{raw_fg} on {raw_chip_bg} over {tokens[surf_name]}",
                    )
                )

    for fg_tok, bg_tok in BUTTON_FILL_PAIRS:
        raw_fg = tokens.get(fg_tok)
        raw_bg = tokens.get(bg_tok)
        if raw_bg is None:
            continue
        if raw_fg is None:
            if require_button_tokens:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode_label}] {fg_tok} on {bg_tok}",
                        ratio=0.0,
                        minimum=min_ratio,
                        detail=f"Missing required button foreground token {fg_tok}",
                    )
                )
            continue
        fg_rgba = parse_color(raw_fg)
        bg_rgba = parse_color(raw_bg)
        if fg_rgba is None or bg_rgba is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {fg_tok} on {bg_tok}",
                    ratio=0.0,
                    minimum=min_ratio,
                    detail=f"Unparseable button colors {raw_fg!r} on {raw_bg!r}",
                )
            )
            continue
        bg_rgb: RGB = (bg_rgba[0], bg_rgba[1], bg_rgba[2])
        eff_fg = composite(fg_rgba, bg_rgb)
        ratio = contrast_ratio(eff_fg, bg_rgb)
        if ratio < min_ratio:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {fg_tok} on {bg_tok}",
                    ratio=ratio,
                    minimum=min_ratio,
                    detail=f"{raw_fg} on {raw_bg}",
                )
            )

    for tok in CONTROL_BORDER_TOKENS:
        raw_ctrl = tokens.get(tok)
        if raw_ctrl is None:
            if "--line" in tokens:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode_label}] {tok}",
                        ratio=0.0,
                        minimum=non_text_min_ratio,
                        detail=f"Missing required interactive control border token {tok}",
                    )
                )
            continue
        ctrl_rgba = parse_color(raw_ctrl)
        if ctrl_rgba is None:
            failures.append(
                ContrastFailure(
                    source=source,
                    label=f"[{mode_label}] {tok}",
                    ratio=0.0,
                    minimum=non_text_min_ratio,
                    detail=f"Unparseable control border color {raw_ctrl!r}",
                )
            )
            continue
        for surf_name, surf_rgb in surfaces:
            eff_ctrl = composite(ctrl_rgba, surf_rgb)
            ratio = contrast_ratio(eff_ctrl, surf_rgb)
            if ratio < non_text_min_ratio:
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{mode_label}] {tok} on {surf_name}",
                        ratio=ratio,
                        minimum=non_text_min_ratio,
                        detail=f"{raw_ctrl} on {tokens[surf_name]}",
                    )
                )

    return failures


def _check_contrast_toggle_rules(source: str, css_text: str) -> list[ContrastFailure]:
    """Ensure active and hovered #contrast-toggle rules beat .tool-btn:hover."""
    failures: list[ContrastFailure] = []
    clean = COMMENT_RE.sub("", css_text)

    active_rule = re.search(
        r'\.tool-btn\.tool-btn--contrast\[aria-pressed="true"\]\s*\{([^}]*)\}',
        clean,
        re.DOTALL,
    )
    if (
        active_rule is None
        or "var(--invert-bg)" not in active_rule.group(1)
        or "var(--invert-fg)" not in active_rule.group(1)
    ):
        failures.append(
            ContrastFailure(
                source=source,
                label='.tool-btn.tool-btn--contrast[aria-pressed="true"]',
                ratio=0.0,
                minimum=HIGH_CONTRAST_MIN_RATIO,
                detail="Must set background: var(--invert-bg) and color: var(--invert-fg) with >= (0,3,0) specificity",
            )
        )

    hover_rule = re.search(
        r'\.tool-btn\.tool-btn--contrast\[aria-pressed="true"\]:hover\s*\{([^}]*)\}',
        clean,
        re.DOTALL,
    )
    if (
        hover_rule is None
        or "var(--invert-bg)" not in hover_rule.group(1)
        or (
            "var(--invert-accent)" not in hover_rule.group(1)
            and "var(--invert-fg)" not in hover_rule.group(1)
        )
    ):
        failures.append(
            ContrastFailure(
                source=source,
                label='.tool-btn.tool-btn--contrast[aria-pressed="true"]:hover',
                ratio=0.0,
                minimum=HIGH_CONTRAST_MIN_RATIO,
                detail="Must explicitly preserve readable inverted bg/fg on hover",
            )
        )

    return failures


def _check_hardcoded_white_on_adaptive_fills(source: str, text: str) -> list[ContrastFailure]:
    """Reject hardcoded white text on adaptive accent/status fills in CSS rules."""
    failures: list[ContrastFailure] = []
    clean = COMMENT_RE.sub("", text)
    adaptive_bg_re = re.compile(r"background(?:-color)?\s*:\s*var\(--(?:app|teal|st-candidate)\)")
    hardcoded_white_re = re.compile(r"(?:^|[\s;])color\s*:\s*(?:#ffffff|#fff|white)\b", re.IGNORECASE)

    for match in CSS_RULE_RE.finditer(clean):
        selector = " ".join(match.group(1).split())
        body = match.group(2)
        if adaptive_bg_re.search(body) and hardcoded_white_re.search(body):
            failures.append(
                ContrastFailure(
                    source=source,
                    label=selector[:60],
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail="Hardcoded white text on adaptive accent/status fill; use var(--on-app) or var(--on-accent)",
                )
            )
    return failures


def _parse_opacity_value(raw_value: str) -> float | None:
    """Parse a CSS opacity declaration value into a float in [0, 1+], or None."""
    cleaned = re.sub(r"\s*!important\s*$", "", raw_value.strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    try:
        if cleaned.endswith("%"):
            return float(cleaned[:-1].strip()) / 100.0
        return float(cleaned)
    except ValueError:
        return None


def _normalize_selector(selector: str) -> str:
    """Collapse whitespace and normalize child combinators for ancestor prefix matching."""
    return re.sub(r"\s*>\s*", " > ", " ".join(selector.split()))


def _has_non_inherited_color_override(body: str) -> bool:
    """Return True if a CSS rule body overrides ``color`` to a non-inherited value."""
    last_val: str | None = None
    for match in COLOR_DECL_RE.finditer(body):
        cleaned = re.sub(r"\s*!important\s*$", "", match.group(1).strip(), flags=re.IGNORECASE).strip()
        if cleaned:
            last_val = cleaned.lower()
    if last_val is None:
        return False
    return last_val not in {"inherit", "currentcolor"}


def _check_text_opacity_guardrails(source: str, text: str) -> list[ContrastFailure]:
    """Reject opacity < 1 on .ruler-anchor and contrast-checked text token rules."""
    failures: list[ContrastFailure] = []
    clean = COMMENT_RE.sub("", text)
    surface_tokens = frozenset(SURFACE_TEXT_TOKENS)

    parsed_rules: list[tuple[str, list[str], str]] = []
    inherited_token_selectors: dict[str, str] = {}

    for match in CSS_RULE_RE.finditer(clean):
        selector_group = " ".join(match.group(1).split())
        selectors = [
            _normalize_selector(part)
            for part in selector_group.split(",")
            if part.strip() and not part.strip().startswith("@")
        ]
        body = match.group(2)
        parsed_rules.append((selector_group, selectors, body))

        color_match = COLOR_TOKEN_RE.search(body)
        if color_match is not None and color_match.group(1) in surface_tokens:
            token = color_match.group(1)
            for sel in selectors:
                inherited_token_selectors[sel] = token

    for selector, selectors, body in parsed_rules:
        opacity_val: float | None = None
        for op_match in OPACITY_DECL_RE.finditer(body):
            parsed = _parse_opacity_value(op_match.group(1))
            if parsed is not None:
                opacity_val = parsed
        if opacity_val is None or opacity_val >= 1.0:
            continue

        if RULER_ANCHOR_SEL_RE.search(selector):
            failures.append(
                ContrastFailure(
                    source=source,
                    label=selector[:60],
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail=f"Opacity {opacity_val:g} < 1 on .ruler-anchor reduces text contrast; remove opacity reduction",
                )
            )
            continue

        if opacity_val <= 0.0:
            continue

        color_match = COLOR_TOKEN_RE.search(body)
        if color_match is not None and color_match.group(1) in surface_tokens:
            token = color_match.group(1)
            failures.append(
                ContrastFailure(
                    source=source,
                    label=selector[:60],
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail=f"Opacity {opacity_val:g} < 1 paired with color: var({token}) reduces effective contrast",
                )
            )
            continue

        if _has_non_inherited_color_override(body):
            continue

        for sel in selectors:
            for ancestor, token in inherited_token_selectors.items():
                if sel.startswith(f"{ancestor} ") or f" {ancestor} " in sel:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=sel[:60],
                            ratio=0.0,
                            minimum=NORMAL_TEXT_MIN_RATIO,
                            detail=(
                                f"Opacity {opacity_val:g} < 1 on descendant of {ancestor} "
                                f"inherits color: var({token}) and reduces effective contrast"
                            ),
                        )
                    )
                    break

    return failures


def _check_control_border_guardrails(source: str, text: str) -> list[ContrastFailure]:
    """Reject resting --line / --line-strong borders on audited interactive controls."""
    failures: list[ContrastFailure] = []
    clean = COMMENT_RE.sub("", text)

    for match in CSS_RULE_RE.finditer(clean):
        selectors = [" ".join(part.split()) for part in match.group(1).split(",")]
        matched = [sel for sel in selectors if sel in AUDITED_CONTROL_SELECTORS]
        if not matched:
            continue
        body = match.group(2)
        border_match = CONTROL_BORDER_TOKEN_RE.search(body)
        if border_match is not None:
            token = border_match.group(1)
            failures.append(
                ContrastFailure(
                    source=source,
                    label=", ".join(matched)[:60],
                    ratio=0.0,
                    minimum=NON_TEXT_MIN_RATIO,
                    detail=f"Resting interactive control border uses var({token}); use var(--line-control)",
                )
            )

    return failures


def check_css_text(
    source: str,
    text: str,
    *,
    is_atlas: bool = False,
    require_high_contrast: bool = True,
    require_button_tokens: bool = True,
) -> list[ContrastFailure]:
    """Check WCAG AA (and optional AAA high-contrast) contrast for CSS/HTML text."""
    failures: list[ContrastFailure] = []
    blocks = _parse_css_blocks(text)
    if not blocks:
        return [
            ContrastFailure(
                source=source,
                label="theme-blocks",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="No CSS custom property token blocks found",
            )
        ]

    has_light = any(
        media is None and any(s.strip() in {":root", '[data-theme="light"]'} for s in sel.split(","))
        for media, sel, _ in blocks
    )
    has_dark = any(
        media is None and any(s.strip() == '[data-theme="dark"]' for s in sel.split(","))
        for media, sel, _ in blocks
    )

    themes_to_check: list[str] = []
    if has_light:
        themes_to_check.append("light")
    if has_dark:
        themes_to_check.append("dark")
    if not themes_to_check:
        return [
            ContrastFailure(
                source=source,
                label="theme-blocks",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="No light/dark theme token blocks found",
            )
        ]

    for theme in themes_to_check:
        aa_tokens = _resolve_mode_tokens(blocks, theme=theme, high_contrast=False)
        failures.extend(
            _check_palette(
                source,
                f"{theme}/AA",
                aa_tokens,
                NORMAL_TEXT_MIN_RATIO,
                non_text_min_ratio=NON_TEXT_MIN_RATIO,
                require_button_tokens=require_button_tokens,
            )
        )
        if require_high_contrast:
            hc_attr = _resolve_mode_tokens(blocks, theme=theme, high_contrast=True, via_media=False)
            hc_media = _resolve_mode_tokens(blocks, theme=theme, high_contrast=True, via_media=True)
            failures.extend(
                _check_palette(
                    source,
                    f"{theme}/HC-attr",
                    hc_attr,
                    HIGH_CONTRAST_MIN_RATIO,
                    non_text_min_ratio=HIGH_CONTRAST_MIN_RATIO,
                    require_button_tokens=require_button_tokens,
                )
            )
            failures.extend(
                _check_palette(
                    source,
                    f"{theme}/HC-media",
                    hc_media,
                    HIGH_CONTRAST_MIN_RATIO,
                    non_text_min_ratio=HIGH_CONTRAST_MIN_RATIO,
                    require_button_tokens=require_button_tokens,
                )
            )
            if hc_attr != hc_media:
                diff_keys = sorted(set(hc_attr).symmetric_difference(hc_media)) + sorted(
                    k for k in set(hc_attr).intersection(hc_media) if hc_attr[k] != hc_media[k]
                )
                failures.append(
                    ContrastFailure(
                        source=source,
                        label=f"[{theme}/HC] attr vs media sync",
                        ratio=0.0,
                        minimum=HIGH_CONTRAST_MIN_RATIO,
                        detail=f"Divergent high-contrast tokens: {', '.join(diff_keys[:8])}",
                    )
                )

    if is_atlas:
        failures.extend(_check_atlas_selectors(source, text))

    return failures


def _check_atlas_selectors(source: str, text: str) -> list[ContrastFailure]:
    """Check scoped WCAG selector invariants in docs/atlas.html."""
    failures: list[ContrastFailure] = []
    wing_active = re.search(
        r"\.wing-tab\.is-active\s+\.wing-tab__code\s*\{([^}]*)\}",
        text,
        re.DOTALL,
    )
    if wing_active is None or "var(--invert-accent)" not in wing_active.group(1):
        failures.append(
            ContrastFailure(
                source=source,
                label=".wing-tab.is-active .wing-tab__code",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="Expected color: var(--invert-accent)",
            )
        )
    pill_cnt = re.search(r"\.pill-btn\s+\.pill-cnt\s*\{([^}]*)\}", text, re.DOTALL)
    if pill_cnt is not None and "opacity:" in pill_cnt.group(1):
        failures.append(
            ContrastFailure(
                source=source,
                label=".pill-btn .pill-cnt",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="Remove opacity reduction on .pill-btn .pill-cnt",
            )
        )
    return failures


def _extract_style_css(html_text: str) -> str:
    """Return concatenated ``<style>...</style>`` bodies from an HTML document."""
    return "\n".join(re.findall(r"<style\b[^>]*>(.*?)</style>", html_text, re.DOTALL | re.IGNORECASE))


def _check_docs_integration(repo_root: pathlib.Path) -> tuple[int, list[ContrastFailure]]:
    checked = 0
    failures: list[ContrastFailure] = []
    docs_dir = repo_root / "docs"

    html_cache: dict[str, str] = {}
    for rel in ("index.html", "atlas.html"):
        path = docs_dir / rel
        if path.is_file():
            html_cache[rel] = path.read_text(encoding="utf-8")

    for rel in ("styles.css", "atlas.html"):
        path = docs_dir / rel
        if not path.is_file():
            continue
        checked += 1
        rel_str = str(path.relative_to(repo_root))
        raw_text = html_cache[rel] if rel in html_cache else path.read_text(encoding="utf-8")
        css_text = _extract_style_css(raw_text) if rel.endswith(".html") else raw_text
        if re.search(r'\[data-theme="dark"\]\s*\{[^}]*--faint\s*:', css_text, re.DOTALL):
            failures.append(
                ContrastFailure(
                    source=rel_str,
                    label="duplicated-dark-tokens",
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail='Duplicated [data-theme="dark"] token block; keep tokens in docs/tokens.css',
                )
            )
        if re.search(r'\[data-theme="light"\]\s*\{[^}]*--faint\s*:', css_text, re.DOTALL):
            failures.append(
                ContrastFailure(
                    source=rel_str,
                    label="duplicated-light-tokens",
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail='Duplicated [data-theme="light"] token block; keep tokens in docs/tokens.css',
                )
            )
        failures.extend(_check_hardcoded_white_on_adaptive_fills(rel_str, css_text))
        failures.extend(_check_text_opacity_guardrails(rel_str, css_text))
        failures.extend(_check_control_border_guardrails(rel_str, css_text))
        if rel == "atlas.html":
            failures.extend(_check_atlas_selectors(rel_str, css_text))

    storage_keys_by_file: dict[str, set[str]] = {}
    for rel in ("index.html", "atlas.html"):
        if rel not in html_cache:
            continue
        rel_str = f"docs/{rel}"
        text = html_cache[rel]
        tokens_pos = text.find('href="tokens.css"')
        if tokens_pos == -1:
            failures.append(
                ContrastFailure(
                    source=rel_str,
                    label="tokens-link",
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail='Missing <link rel="stylesheet" href="tokens.css" />',
                )
            )
        else:
            style_marker = 'href="styles.css' if rel == "index.html" else "<style>"
            style_pos = text.find(style_marker)
            if style_pos != -1 and tokens_pos > style_pos:
                failures.append(
                    ContrastFailure(
                        source=rel_str,
                        label="tokens-order",
                        ratio=0.0,
                        minimum=NORMAL_TEXT_MIN_RATIO,
                        detail=f"tokens.css must be loaded before {style_marker}",
                    )
                )
        if 'id="contrast-toggle"' not in text or 'aria-pressed="' not in text:
            failures.append(
                ContrastFailure(
                    source=rel_str,
                    label="#contrast-toggle",
                    ratio=0.0,
                    minimum=HIGH_CONTRAST_MIN_RATIO,
                    detail="Missing #contrast-toggle button with aria-pressed",
                )
            )
        storage_keys_by_file[rel_str] = set(CONTRAST_STORAGE_KEY_RE.findall(text))

    app_js = docs_dir / "app.js"
    if app_js.is_file():
        rel_str = str(app_js.relative_to(repo_root))
        storage_keys_by_file[rel_str] = set(
            CONTRAST_STORAGE_KEY_RE.findall(app_js.read_text(encoding="utf-8"))
        )

    all_keys: set[str] = set()
    for rel_str, keys in storage_keys_by_file.items():
        all_keys.update(keys)
        if not keys:
            failures.append(
                ContrastFailure(
                    source=rel_str,
                    label="contrast-storage-key",
                    ratio=0.0,
                    minimum=NORMAL_TEXT_MIN_RATIO,
                    detail="Missing localStorage contrast preference key",
                )
            )
        for key in sorted(keys):
            if "atlas-contrast" in key:
                failures.append(
                    ContrastFailure(
                        source=rel_str,
                        label="contrast-storage-key",
                        ratio=0.0,
                        minimum=NORMAL_TEXT_MIN_RATIO,
                        detail=f"Disallowed page-scoped key {key!r}; share one canonical contrast key across pages",
                    )
                )
    if len(all_keys) > 1:
        failures.append(
            ContrastFailure(
                source="docs/",
                label="contrast-storage-sync",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail=f"Mismatched contrast localStorage keys across pages: {sorted(all_keys)}",
            )
        )

    return checked, failures


def _parse_reference_rules(css_text: str) -> list[tuple[list[str], dict[str, str]]]:
    """Return list of (selectors, {property: value}) from flat CSS rules."""
    clean = COMMENT_RE.sub("", css_text)
    rules: list[tuple[list[str], dict[str, str]]] = []
    for match in CSS_RULE_RE.finditer(clean):
        selector_group = " ".join(match.group(1).split())
        if selector_group.startswith("@"):
            continue
        selectors = [" ".join(sel.split()) for sel in selector_group.split(",") if sel.strip()]
        decls = {m.group(1).strip().lower(): m.group(2).strip() for m in PROP_RE.finditer(match.group(2))}
        if selectors and decls:
            rules.append((selectors, decls))
    return rules


def _resolve_reference_color(value: str | None, tokens: dict[str, str]) -> RGBA | None:
    """Resolve a CSS color value or var(--token) reference into RGBA."""
    if not value:
        return None
    cleaned = value.strip()
    var_match = re.match(r"^var\(\s*(--[a-zA-Z0-9_-]+)\s*\)$", cleaned)
    if var_match:
        cleaned = tokens.get(var_match.group(1), "").strip()
    return parse_color(cleaned)


def _extract_outline_color(outline_value: str | None, tokens: dict[str, str]) -> RGBA | None:
    """Extract the color component from a CSS outline shorthand declaration."""
    if not outline_value:
        return None
    for part in outline_value.split():
        color = _resolve_reference_color(part, tokens)
        if color is not None:
            return color
    return None


def _check_color_pair(
    failures: list[ContrastFailure],
    source: str,
    label: str,
    fg: RGBA | None,
    bg: RGB,
    minimum: float,
    detail: str,
) -> None:
    if fg is None:
        failures.append(
            ContrastFailure(
                source=source,
                label=label,
                ratio=0.0,
                minimum=minimum,
                detail=f"Missing or unparseable color ({detail})",
            )
        )
        return
    ratio = contrast_ratio(composite(fg, bg), bg)
    if ratio < minimum:
        failures.append(
            ContrastFailure(
                source=source,
                label=label,
                ratio=ratio,
                minimum=minimum,
                detail=detail,
            )
        )


def check_reference_a11y_css(source: str, css_text: str) -> list[ContrastFailure]:
    """Verify WCAG 2.2 AA text/syntax (>= 4.5:1) and focus-ring (>= 3.0:1) tokens in reference-a11y.css."""
    rules = _parse_reference_rules(css_text)
    light_tokens: dict[str, str] = {}
    dark_tokens: dict[str, str] = {}
    selector_props: dict[str, dict[str, str]] = {}

    light_token_selectors = {
        ":root",
        '[data-md-color-scheme="default"]',
        '[data-md-color-primary="teal"]',
        '[data-md-color-accent="deep-orange"]',
        '[data-md-color-scheme="default"][data-md-color-primary="teal"]',
        '[data-md-color-scheme="default"][data-md-color-accent="deep-orange"]',
    }
    dark_token_selectors = {
        '[data-md-color-scheme="slate"]',
        '[data-md-color-scheme="slate"][data-md-color-primary="teal"]',
        '[data-md-color-scheme="slate"][data-md-color-accent="deep-orange"]',
    }

    for selectors, decls in rules:
        custom_decls = {k: v for k, v in decls.items() if k.startswith("--")}
        if custom_decls:
            if any(sel in light_token_selectors for sel in selectors):
                light_tokens.update(custom_decls)
            if any(sel in dark_token_selectors for sel in selectors):
                dark_tokens.update(custom_decls)
        for sel in selectors:
            selector_props.setdefault(sel, {}).update(decls)

    failures: list[ContrastFailure] = []

    # Primary header / tabs surface
    primary_raw = light_tokens.get("--md-primary-fg-color") or dark_tokens.get("--md-primary-fg-color")
    primary_rgba = parse_color(primary_raw) if primary_raw else None
    if primary_rgba is None:
        failures.append(
            ContrastFailure(
                source=source,
                label="--md-primary-fg-color",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="Missing --md-primary-fg-color override",
            )
        )
        return failures
    primary_bg: RGB = (primary_rgba[0], primary_rgba[1], primary_rgba[2])

    # Header white text on primary surface (>= 4.5:1)
    _check_color_pair(
        failures,
        source,
        "[reference/header] #ffffff on --md-primary-fg-color",
        (255.0, 255.0, 255.0, 1.0),
        primary_bg,
        NORMAL_TEXT_MIN_RATIO,
        f"#ffffff on {primary_raw}",
    )

    # Inactive tabs link color & opacity == 1 (>= 4.5:1)
    tabs_props = selector_props.get(".md-tabs__link", {})
    tabs_opacity = tabs_props.get("opacity", "").strip()
    if tabs_opacity != "1":
        failures.append(
            ContrastFailure(
                source=source,
                label="[reference/tabs] .md-tabs__link opacity",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail=f"Expected opacity: 1, got {tabs_opacity!r}",
            )
        )
    tabs_color = _resolve_reference_color(tabs_props.get("color"), light_tokens)
    _check_color_pair(
        failures,
        source,
        "[reference/tabs] .md-tabs__link on --md-primary-fg-color",
        tabs_color,
        primary_bg,
        NORMAL_TEXT_MIN_RATIO,
        f"{tabs_props.get('color')} on {primary_raw}",
    )

    # Light & dark inline link colors (>= 4.5:1)
    light_link_raw = light_tokens.get("--md-typeset-a-color")
    light_link = _resolve_reference_color(light_link_raw, light_tokens)
    for bg_name, bg_rgb in MKDOCS_LIGHT_SURFACES:
        _check_color_pair(
            failures,
            source,
            f"[reference/light] --md-typeset-a-color on {bg_name}",
            light_link,
            bg_rgb,
            NORMAL_TEXT_MIN_RATIO,
            f"{light_link_raw} on {bg_name}",
        )

    dark_link_raw = dark_tokens.get("--md-typeset-a-color")
    dark_link = _resolve_reference_color(dark_link_raw, dark_tokens)
    for bg_name, bg_rgb in MKDOCS_DARK_SURFACES:
        _check_color_pair(
            failures,
            source,
            f"[reference/dark] --md-typeset-a-color on {bg_name}",
            dark_link,
            bg_rgb,
            NORMAL_TEXT_MIN_RATIO,
            f"{dark_link_raw} on {bg_name}",
        )

    # Footer copyright text on #171717 (>= 4.5:1)
    copyright_raw = selector_props.get(".md-copyright", {}).get("color")
    _check_color_pair(
        failures,
        source,
        "[reference/footer] .md-copyright on #171717",
        _resolve_reference_color(copyright_raw, light_tokens),
        MKDOCS_FOOTER_BG,
        NORMAL_TEXT_MIN_RATIO,
        f"{copyright_raw} on #171717",
    )

    # Pygments syntax highlight tokens (>= 4.5:1)
    syntax_checks: tuple[tuple[str, str, RGB, str], ...] = (
        (
            '[data-md-color-scheme="default"] .highlight .c1',
            "light .c1",
            MKDOCS_LIGHT_SURFACES[1][1],
            "#f5f5f5",
        ),
        ('[data-md-color-scheme="slate"] .highlight .nb', "dark .nb", MKDOCS_DARK_SURFACES[1][1], "#272a35"),
        ('[data-md-color-scheme="slate"] .highlight .mf', "dark .mf", MKDOCS_DARK_SURFACES[1][1], "#272a35"),
        ('[data-md-color-scheme="slate"] .highlight .c1', "dark .c1", MKDOCS_DARK_SURFACES[1][1], "#272a35"),
    )
    for selector, short_name, bg_rgb, bg_name in syntax_checks:
        color_raw = selector_props.get(selector, {}).get("color")
        _check_color_pair(
            failures,
            source,
            f"[reference/syntax] {short_name} on {bg_name}",
            _resolve_reference_color(color_raw, dark_tokens if "slate" in selector else light_tokens),
            bg_rgb,
            NORMAL_TEXT_MIN_RATIO,
            f"{color_raw} on {bg_name}",
        )

    # Focus rings on light & dark page surfaces (>= 3.0:1)
    page_focus_outline = selector_props.get(":focus-visible", {}).get("outline")
    light_focus_color = _extract_outline_color(page_focus_outline, light_tokens)
    for bg_name, bg_rgb in MKDOCS_LIGHT_SURFACES:
        _check_color_pair(
            failures,
            source,
            f"[reference/focus/light] :focus-visible on {bg_name}",
            light_focus_color,
            bg_rgb,
            FOCUS_RING_MIN_RATIO,
            f"outline {page_focus_outline!r} ({light_tokens.get('--md-accent-fg-color')}) on {bg_name}",
        )

    dark_focus_color = _extract_outline_color(page_focus_outline, dark_tokens)
    for bg_name, bg_rgb in MKDOCS_DARK_SURFACES:
        _check_color_pair(
            failures,
            source,
            f"[reference/focus/dark] :focus-visible on {bg_name}",
            dark_focus_color,
            bg_rgb,
            FOCUS_RING_MIN_RATIO,
            f"outline {page_focus_outline!r} ({dark_tokens.get('--md-accent-fg-color')}) on {bg_name}",
        )

    # Focus rings inside header & tabs on primary surface (>= 3.0:1)
    for header_sel in (".md-header :focus-visible", ".md-tabs :focus-visible"):
        header_outline = selector_props.get(header_sel, {}).get("outline")
        header_focus_color = _extract_outline_color(header_outline, light_tokens)
        _check_color_pair(
            failures,
            source,
            f"[reference/focus/header] {header_sel} on --md-primary-fg-color",
            header_focus_color,
            primary_bg,
            FOCUS_RING_MIN_RATIO,
            f"outline {header_outline!r} on {primary_raw}",
        )

    return failures


def run_repo_checks(repo_root: pathlib.Path) -> tuple[int, list[ContrastFailure]]:
    """Run all applicable documentation CSS contrast checks for a repository."""
    checked = 0
    failures: list[ContrastFailure] = []

    reference_a11y_css = repo_root / "docs" / "reference-a11y.css"
    if reference_a11y_css.is_file():
        checked += 1
        failures.extend(
            check_reference_a11y_css(
                str(reference_a11y_css.relative_to(repo_root)),
                reference_a11y_css.read_text(encoding="utf-8"),
            )
        )

    tokens_css = repo_root / "docs" / "tokens.css"
    if tokens_css.is_file():
        checked += 1
        rel_str = str(tokens_css.relative_to(repo_root))
        css_text = tokens_css.read_text(encoding="utf-8")
        failures.extend(
            check_css_text(
                rel_str,
                css_text,
                is_atlas=False,
                require_high_contrast=True,
                require_button_tokens=True,
            )
        )
        failures.extend(_check_contrast_toggle_rules(rel_str, css_text))
        extra_checked, integration_failures = _check_docs_integration(repo_root)
        checked += extra_checked
        failures.extend(integration_failures)
        return checked, failures

    styles_css = repo_root / "docs" / "styles.css"
    if styles_css.is_file():
        checked += 1
        failures.extend(
            check_css_text(
                str(styles_css.relative_to(repo_root)),
                styles_css.read_text(encoding="utf-8"),
                is_atlas=False,
                require_high_contrast=False,
                require_button_tokens=False,
            )
        )

    atlas_html = repo_root / "docs" / "atlas.html"
    if atlas_html.is_file():
        checked += 1
        failures.extend(
            check_css_text(
                str(atlas_html.relative_to(repo_root)),
                atlas_html.read_text(encoding="utf-8"),
                is_atlas=True,
                require_high_contrast=False,
                require_button_tokens=False,
            )
        )

    return checked, failures


def run_self_test() -> int:
    """Verify the checker detects low-contrast tokens, HC failures, and selector regressions."""
    bad_css = """
    :root, [data-theme="light"] {
      --bg: #f2f1ee;
      --bg-raised: #faf9f7;
      --bg-sunken: #e9e8e4;
      --faint: rgba(16, 16, 20, 0.42);
      --teal: #0f766e;
      --invert-bg: #101014;
      --invert-fg: #f2f1ee;
      --invert-accent: #5eead4;
      --st-candidate: #7c3aed;
      --st-candidate-bg: rgba(124, 58, 237, 0.10);
    }
    """
    css_failures = check_css_text(
        "synthetic.css",
        bad_css,
        require_high_contrast=False,
        require_button_tokens=False,
    )
    if not any("--faint on --bg-sunken" in f.label for f in css_failures):
        print("SELF-TEST FAIL: expected --faint on --bg-sunken to fail", file=sys.stderr)
        return 1
    if not any("--teal on --bg-sunken" in f.label for f in css_failures):
        print("SELF-TEST FAIL: expected borderline --teal on --bg-sunken to fail", file=sys.stderr)
        return 1
    if not any("--st-candidate on --st-candidate-bg over --bg-sunken" in f.label for f in css_failures):
        print(
            "SELF-TEST FAIL: expected dynamic --st-candidate chip over --bg-sunken to fail", file=sys.stderr
        )
        return 1

    bad_hc_button = """
    :root, [data-theme="light"] {
      --bg: #f2f1ee;
      --bg-raised: #faf9f7;
      --bg-sunken: #e9e8e4;
      --ink: #101014;
      --app: #0d4f8b;
      --on-app: #ffffff;
      --invert-bg: #101014;
      --invert-fg: #f2f1ee;
    }
    [data-theme="dark"] {
      --bg: #121316;
      --bg-raised: #101014;
      --bg-sunken: #060607;
      --ink: #f2f1ee;
      --app: #38bdf8;
      --on-app: #0b0b0c;
      --invert-bg: #ffffff;
      --invert-fg: #0b0b0c;
    }
    :root[data-contrast="high"], [data-theme="light"][data-contrast="high"] {
      --bg: #ffffff;
      --bg-raised: #ffffff;
      --bg-sunken: #f0f0f0;
      --ink: #000000;
      --app: #003d6b;
      --on-app: #ffffff;
      --invert-bg: #000000;
      --invert-fg: #ffffff;
    }
    [data-theme="dark"][data-contrast="high"] {
      --bg: #000000;
      --bg-raised: #000000;
      --bg-sunken: #0a0a0a;
      --ink: #ffffff;
      --app: #7dd3fc;
      --on-app: #ffffff;
      --invert-bg: #ffffff;
      --invert-fg: #000000;
    }
    @media (prefers-contrast: more) {
      :root:not([data-contrast="standard"]), [data-theme="light"]:not([data-contrast="standard"]) {
        --bg: #ffffff;
        --bg-raised: #ffffff;
        --bg-sunken: #f0f0f0;
        --ink: #000000;
        --app: #003d6b;
        --on-app: #ffffff;
        --invert-bg: #000000;
        --invert-fg: #ffffff;
      }
      [data-theme="dark"]:not([data-contrast="standard"]) {
        --bg: #000000;
        --bg-raised: #000000;
        --bg-sunken: #0a0a0a;
        --ink: #ffffff;
        --app: #7dd3fc;
        --on-app: #ffffff;
        --invert-bg: #ffffff;
        --invert-fg: #000000;
      }
    }
    """
    hc_failures = check_css_text("synthetic-hc-bad.css", bad_hc_button)
    if not any("[dark/HC-attr] --on-app on --app" in f.label for f in hc_failures):
        print("SELF-TEST FAIL: expected white text on Dark HC --app to fail", file=sys.stderr)
        return 1

    bad_atlas_css = """
    .wing-tab.is-active .wing-tab__code { color: var(--teal); }
    .pill-btn .pill-cnt { opacity: 0.72; }
    .github-cta:hover { background: var(--app); color: #ffffff; }
    """
    atlas_failures = _check_atlas_selectors("synthetic-atlas.html", bad_atlas_css)
    atlas_failures.extend(_check_hardcoded_white_on_adaptive_fills("synthetic-atlas.html", bad_atlas_css))
    if len(atlas_failures) != 3:
        print(
            f"SELF-TEST FAIL: expected 3 atlas selector/button failures, got {len(atlas_failures)}",
            file=sys.stderr,
        )
        return 1

    bad_opacity_css = """
    .ruler-anchor { color: var(--muted); opacity: 0.78; }
    html[data-ruler-scrub="on"] .ruler-anchor { opacity: 0.85; }
    .hint-text { color: var(--faint); opacity: 0.8; }
    .footer-ecosystem__links { color: var(--muted); }
    .footer-ecosystem__links a span { opacity: 0.72; }
    .secondary-meta { color: var(--faint); }
    .secondary-meta > small { opacity: 0.82; }
    .footer-ecosystem__links .badge { color: var(--invert-fg); opacity: 0.85; }
    html.js-reveal [data-reveal] { opacity: 0; }
    @keyframes fade-in { 0% { opacity: 0; } 100% { opacity: 1; } }
    .edge-path { opacity: 0.28; }
    .world.has-focus .edge-path { opacity: 0.08; }
    .ruler-anchor:hover { color: var(--ink-strong); opacity: 1; }
    """
    opacity_failures = _check_text_opacity_guardrails("synthetic-styles.css", bad_opacity_css)
    expected_opacity_labels = {
        ".ruler-anchor",
        'html[data-ruler-scrub="on"] .ruler-anchor',
        ".hint-text",
        ".footer-ecosystem__links a span",
        ".secondary-meta > small",
    }
    actual_opacity_labels = {f.label for f in opacity_failures}
    if (
        len(opacity_failures) != len(expected_opacity_labels)
        or actual_opacity_labels != expected_opacity_labels
    ):
        print(
            f"SELF-TEST FAIL: expected opacity guardrail failures {sorted(expected_opacity_labels)}, "
            f"got {sorted(actual_opacity_labels)}",
            file=sys.stderr,
        )
        return 1

    good_css = bad_hc_button.replace(
        "--on-app: #ffffff;\n      --invert-bg: #ffffff;", "--on-app: #000000;\n      --invert-bg: #ffffff;"
    ).replace(
        "--on-app: #ffffff;\n        --invert-bg: #ffffff;",
        "--on-app: #000000;\n        --invert-bg: #ffffff;",
    )
    if check_css_text("synthetic-good.css", good_css):
        print("SELF-TEST FAIL: expected compliant AA + HC CSS tokens to pass", file=sys.stderr)
        return 1

    bad_ref_css = """
    :root, [data-md-color-scheme="default"] {
      --md-primary-fg-color: #009485;
      --md-typeset-a-color: #009485;
      --md-accent-fg-color: #ffe0b2;
    }
    [data-md-color-scheme="slate"] {
      --md-typeset-a-color: #009485;
      --md-accent-fg-color: #3a3f4b;
    }
    .md-tabs__link { opacity: 0.7; color: #ffffff; }
    :focus-visible { outline: 2px solid var(--md-accent-fg-color); }
    .md-header :focus-visible, .md-tabs :focus-visible { outline: 2px solid #00a896; }
    .md-copyright { color: #555555; }
    [data-md-color-scheme="default"] .highlight .c1 { color: #999999; }
    [data-md-color-scheme="slate"] .highlight .nb { color: #9383e2; }
    [data-md-color-scheme="slate"] .highlight .mf { color: #e6695b; }
    [data-md-color-scheme="slate"] .highlight .c1 { color: #666666; }
    """
    ref_bad_failures = check_reference_a11y_css("synthetic-ref-bad.css", bad_ref_css)
    if not any("[reference/header]" in f.label for f in ref_bad_failures):
        print("SELF-TEST FAIL: expected low-contrast reference header to fail", file=sys.stderr)
        return 1
    if not any("[reference/syntax] dark .nb" in f.label for f in ref_bad_failures):
        print("SELF-TEST FAIL: expected low-contrast dark .nb syntax token to fail", file=sys.stderr)
        return 1
    if not any("[reference/focus/light]" in f.label for f in ref_bad_failures):
        print("SELF-TEST FAIL: expected low-contrast light focus ring to fail", file=sys.stderr)
        return 1
    if not any("[reference/focus/header]" in f.label for f in ref_bad_failures):
        print("SELF-TEST FAIL: expected low-contrast header focus ring to fail", file=sys.stderr)
        return 1

    good_ref_css = """
    :root, [data-md-color-scheme="default"] {
      --md-primary-fg-color: #006d62;
      --md-typeset-a-color: #006d62;
      --md-accent-fg-color: #bf360c;
    }
    [data-md-color-scheme="slate"] {
      --md-primary-fg-color: #006d62;
      --md-typeset-a-color: #4dd0c4;
      --md-accent-fg-color: #ff9e64;
    }
    .md-tabs__link { opacity: 1; color: #e0f2f1; }
    :focus-visible { outline: 2px solid var(--md-accent-fg-color); }
    .md-header :focus-visible, .md-tabs :focus-visible { outline: 2px solid #ffffff; }
    .md-copyright { color: #a6a6a6; }
    [data-md-color-scheme="default"] .highlight .c1 { color: #595959; }
    [data-md-color-scheme="slate"] .highlight .nb { color: #a79af0; }
    [data-md-color-scheme="slate"] .highlight .mf { color: #f48477; }
    [data-md-color-scheme="slate"] .highlight .c1 { color: #9da5b4; }
    """
    if check_reference_a11y_css("synthetic-ref-good.css", good_ref_css):
        print("SELF-TEST FAIL: expected compliant reference-a11y.css to pass", file=sys.stderr)
        return 1

    print("CONTRAST_SELF_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify WCAG 2.2 AA and AAA contrast for docs CSS tokens.")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of tools/).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests verifying failure on sub-threshold inputs.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    checked, failures = run_repo_checks(args.root.resolve())
    if checked == 0:
        print(f"CONTRAST_CHECK_ERROR: no CSS targets found under {args.root}", file=sys.stderr)
        return 1

    if failures:
        print(f"CONTRAST_CHECK_FAILED ({len(failures)} violations):", file=sys.stderr)
        for item in failures:
            print(
                f"  - {item.source} :: {item.label} -> {item.ratio:.2f}:1 "
                f"(min {item.minimum:.1f}:1) [{item.detail}]",
                file=sys.stderr,
            )
        return 1

    print(f"CONTRAST_CHECK_OK (files={checked}, violations=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
