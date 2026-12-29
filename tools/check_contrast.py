#!/usr/bin/env python3
"""Verify WCAG 2.2 AA color contrast for documentation CSS tokens and SVG diagrams.

Checks:
- CSS custom property token pairs in ``docs/styles.css`` and ``docs/atlas.html``
  for both light and dark themes (normal text >= 4.5:1 against ``--bg``,
  ``--bg-raised``, ``--invert-bg``, and alpha-composited status chip backgrounds).
- Active wing tab and filter pill rules in ``docs/atlas.html``.
- ``<text>`` and ``<tspan>`` fills against their enclosing SVG backgrounds in
  ``assets/*.svg`` (normal text >= 4.5:1, large text >= 3.0:1).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

NORMAL_TEXT_MIN_RATIO = 4.5
LARGE_TEXT_MIN_RATIO = 3.0

RGBA = tuple[float, float, float, float]
RGB = tuple[float, float, float]

HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
RGBA_RE = re.compile(r"^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$")
TOKEN_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);")
TRANSLATE_RE = re.compile(r"translate\(\s*([-0-9.]+)(?:[\s,]+([-0-9.]+))?\s*\)")

LIGHT_THEME_RE = re.compile(
    r':root,\s*\[data-theme="light"\]\s*\{([^}]*)\}',
    re.DOTALL,
)
DARK_THEME_RE = re.compile(
    r'\[data-theme="dark"\]\s*\{([^}]*)\}',
    re.DOTALL,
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
    "--syn-kw",
    "--syn-fn",
    "--syn-str",
    "--syn-cmt",
)

INVERT_TEXT_TOKENS = (
    "--invert-fg",
    "--invert-accent",
)

STATUS_CHIP_TOKENS = (
    ("--st-implemented", "--st-implemented-bg"),
    ("--st-companion", "--st-companion-bg"),
    ("--st-planned_issue", "--st-planned_issue-bg"),
)


@dataclass(frozen=True)
class ContrastFailure:
    source: str
    label: str
    ratio: float
    minimum: float
    detail: str


@dataclass(frozen=True)
class SvgShape:
    kind: str  # "rect" | "circle"
    coords: tuple[float, float, float, float]
    color: RGBA


def parse_color(value: str) -> RGBA | None:
    """Parse a CSS/SVG hex or rgb()/rgba() color string into (r, g, b, a)."""
    cleaned = value.strip()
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


def extract_theme_tokens(text: str) -> dict[str, dict[str, str]]:
    """Extract light and dark CSS custom property blocks from CSS or HTML text."""
    themes: dict[str, dict[str, str]] = {}
    for theme_name, pattern in (("light", LIGHT_THEME_RE), ("dark", DARK_THEME_RE)):
        match = pattern.search(text)
        if match is None:
            continue
        tokens: dict[str, str] = {}
        for name, raw_val in TOKEN_RE.findall(match.group(1)):
            tokens[name.strip()] = raw_val.strip()
        themes[theme_name] = tokens
    return themes


def check_css_text(source: str, text: str, *, is_atlas: bool = False) -> list[ContrastFailure]:
    """Check WCAG AA contrast for all light and dark theme token pairs in CSS/HTML."""
    failures: list[ContrastFailure] = []
    themes = extract_theme_tokens(text)
    if not themes:
        return [
            ContrastFailure(
                source=source,
                label="theme-blocks",
                ratio=0.0,
                minimum=NORMAL_TEXT_MIN_RATIO,
                detail="No light/dark theme token blocks found",
            )
        ]

    for theme_name, tokens in themes.items():
        bg_raw = tokens.get("--bg")
        bg_raised_raw = tokens.get("--bg-raised")
        invert_bg_raw = tokens.get("--invert-bg")

        surfaces: list[tuple[str, RGB]] = []
        for surf_name, raw in (("--bg", bg_raw), ("--bg-raised", bg_raised_raw)):
            if raw is None:
                continue
            parsed = parse_color(raw)
            if parsed is not None:
                surfaces.append((surf_name, (parsed[0], parsed[1], parsed[2])))

        for tok in SURFACE_TEXT_TOKENS:
            raw_fg = tokens.get(tok)
            if raw_fg is None:
                continue
            fg_rgba = parse_color(raw_fg)
            if fg_rgba is None:
                continue
            for surf_name, surf_rgb in surfaces:
                eff_fg = composite(fg_rgba, surf_rgb)
                ratio = contrast_ratio(eff_fg, surf_rgb)
                if ratio < NORMAL_TEXT_MIN_RATIO:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f"[{theme_name}] {tok} on {surf_name}",
                            ratio=ratio,
                            minimum=NORMAL_TEXT_MIN_RATIO,
                            detail=f"{raw_fg} on {tokens[surf_name]}",
                        )
                    )

        if invert_bg_raw is not None:
            inv_parsed = parse_color(invert_bg_raw)
            if inv_parsed is not None:
                inv_bg_rgb: RGB = (inv_parsed[0], inv_parsed[1], inv_parsed[2])
                for tok in INVERT_TEXT_TOKENS:
                    raw_fg = tokens.get(tok)
                    if raw_fg is None:
                        continue
                    fg_rgba = parse_color(raw_fg)
                    if fg_rgba is None:
                        continue
                    eff_fg = composite(fg_rgba, inv_bg_rgb)
                    ratio = contrast_ratio(eff_fg, inv_bg_rgb)
                    if ratio < NORMAL_TEXT_MIN_RATIO:
                        failures.append(
                            ContrastFailure(
                                source=source,
                                label=f"[{theme_name}] {tok} on --invert-bg",
                                ratio=ratio,
                                minimum=NORMAL_TEXT_MIN_RATIO,
                                detail=f"{raw_fg} on {invert_bg_raw}",
                            )
                        )

        for fg_tok, bg_tok in STATUS_CHIP_TOKENS:
            raw_fg = tokens.get(fg_tok)
            raw_chip_bg = tokens.get(bg_tok)
            if raw_fg is None or raw_chip_bg is None:
                continue
            fg_rgba = parse_color(raw_fg)
            chip_rgba = parse_color(raw_chip_bg)
            if fg_rgba is None or chip_rgba is None:
                continue
            for surf_name, surf_rgb in surfaces:
                chip_rgb = composite(chip_rgba, surf_rgb)
                eff_fg = composite(fg_rgba, chip_rgb)
                ratio = contrast_ratio(eff_fg, chip_rgb)
                if ratio < NORMAL_TEXT_MIN_RATIO:
                    failures.append(
                        ContrastFailure(
                            source=source,
                            label=f"[{theme_name}] {fg_tok} on {bg_tok} over {surf_name}",
                            ratio=ratio,
                            minimum=NORMAL_TEXT_MIN_RATIO,
                            detail=f"{raw_fg} on {raw_chip_bg} over {tokens[surf_name]}",
                        )
                    )

    if is_atlas:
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


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    cleaned = value.strip().rstrip("pxpt%")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return (0.0, 0.0)
    dx = 0.0
    dy = 0.0
    for match in TRANSLATE_RE.finditer(transform):
        dx += float(match.group(1))
        if match.group(2) is not None:
            dy += float(match.group(2))
    return (dx, dy)


def _background_at(x: float, y: float, shapes: list[SvgShape]) -> RGB:
    bg: RGB = (255.0, 255.0, 255.0)
    for shape in shapes:
        if shape.kind == "rect":
            rx, ry, rw, rh = shape.coords
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                bg = composite(shape.color, bg)
        elif shape.kind == "circle":
            cx, cy, r, _ = shape.coords
            if (x - cx) ** 2 + (y - cy) ** 2 <= r**2:
                bg = composite(shape.color, bg)
    return bg


def _min_ratio_for_font(font_size_px: float, font_weight: str | None) -> float:
    is_bold = font_weight in {"bold", "700", "800", "900"}
    if font_size_px >= 24.0 or (is_bold and font_size_px >= 18.66):
        return LARGE_TEXT_MIN_RATIO
    return NORMAL_TEXT_MIN_RATIO


def check_svg_text(source: str, svg_xml: str) -> list[ContrastFailure]:
    """Check WCAG AA contrast for every <text> and <tspan> in an SVG document."""
    root = ET.fromstring(svg_xml)
    shapes: list[SvgShape] = []
    failures: list[ContrastFailure] = []

    def walk(elem: ET.Element, tx: float, ty: float) -> None:
        edx, edy = _parse_translate(elem.attrib.get("transform"))
        cur_x = tx + edx
        cur_y = ty + edy
        tag = _local_tag(elem.tag)

        if tag == "rect":
            fill_str = elem.attrib.get("fill")
            if fill_str and not fill_str.startswith("url(") and fill_str != "none":
                parsed = parse_color(fill_str)
                if parsed is not None:
                    opacity = _parse_float(elem.attrib.get("fill-opacity"), 1.0)
                    color = (parsed[0], parsed[1], parsed[2], parsed[3] * opacity)
                    shapes.append(
                        SvgShape(
                            kind="rect",
                            coords=(
                                cur_x + _parse_float(elem.attrib.get("x")),
                                cur_y + _parse_float(elem.attrib.get("y")),
                                _parse_float(elem.attrib.get("width")),
                                _parse_float(elem.attrib.get("height")),
                            ),
                            color=color,
                        )
                    )
        elif tag == "circle":
            fill_str = elem.attrib.get("fill")
            if fill_str and not fill_str.startswith("url(") and fill_str != "none":
                parsed = parse_color(fill_str)
                if parsed is not None:
                    opacity = _parse_float(elem.attrib.get("fill-opacity"), 1.0)
                    color = (parsed[0], parsed[1], parsed[2], parsed[3] * opacity)
                    shapes.append(
                        SvgShape(
                            kind="circle",
                            coords=(
                                cur_x + _parse_float(elem.attrib.get("cx")),
                                cur_y + _parse_float(elem.attrib.get("cy")),
                                _parse_float(elem.attrib.get("r")),
                                0.0,
                            ),
                            color=color,
                        )
                    )
        elif tag == "text":
            x = cur_x + _parse_float(elem.attrib.get("x"))
            y = cur_y + _parse_float(elem.attrib.get("y"))
            base_fill = elem.attrib.get("fill", "#000000")
            base_size = _parse_float(elem.attrib.get("font-size"), 12.0)
            base_weight = elem.attrib.get("font-weight")
            # Sample slightly above baseline (y - 0.35 * size) to land inside the glyph box
            sample_y = y - 0.35 * base_size
            bg_rgb = _background_at(x, sample_y, shapes)

            if (elem.text or "").strip():
                fg = parse_color(base_fill)
                if fg is not None:
                    eff_fg = composite(fg, bg_rgb)
                    ratio = contrast_ratio(eff_fg, bg_rgb)
                    minimum = _min_ratio_for_font(base_size, base_weight)
                    if ratio < minimum:
                        snippet = (elem.text or "").strip()[:40]
                        failures.append(
                            ContrastFailure(
                                source=source,
                                label=f'<text "{snippet}">',
                                ratio=ratio,
                                minimum=minimum,
                                detail=f"fill={base_fill} on rgb{tuple(round(c) for c in bg_rgb)}",
                            )
                        )

            for child in elem:
                if _local_tag(child.tag) != "tspan":
                    continue
                if not (child.text or "").strip():
                    continue
                child_fill = child.attrib.get("fill", base_fill)
                child_size = _parse_float(child.attrib.get("font-size"), base_size)
                child_weight = child.attrib.get("font-weight", base_weight)
                fg = parse_color(child_fill)
                if fg is not None:
                    eff_fg = composite(fg, bg_rgb)
                    ratio = contrast_ratio(eff_fg, bg_rgb)
                    minimum = _min_ratio_for_font(child_size, child_weight)
                    if ratio < minimum:
                        snippet = (child.text or "").strip()[:40]
                        failures.append(
                            ContrastFailure(
                                source=source,
                                label=f'<tspan "{snippet}">',
                                ratio=ratio,
                                minimum=minimum,
                                detail=f"fill={child_fill} on rgb{tuple(round(c) for c in bg_rgb)}",
                            )
                        )
            return

        for child in elem:
            walk(child, cur_x, cur_y)

    walk(root, 0.0, 0.0)
    return failures


def run_repo_checks(repo_root: pathlib.Path) -> tuple[int, list[ContrastFailure]]:
    """Run all applicable CSS and SVG contrast checks for a repository."""
    checked = 0
    failures: list[ContrastFailure] = []

    styles_css = repo_root / "docs" / "styles.css"
    if styles_css.is_file():
        checked += 1
        failures.extend(
            check_css_text(
                str(styles_css.relative_to(repo_root)),
                styles_css.read_text(encoding="utf-8"),
                is_atlas=False,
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
            )
        )

    assets_dir = repo_root / "assets"
    if assets_dir.is_dir():
        for svg_path in sorted(assets_dir.glob("*.svg")):
            checked += 1
            failures.extend(
                check_svg_text(
                    str(svg_path.relative_to(repo_root)),
                    svg_path.read_text(encoding="utf-8"),
                )
            )

    return checked, failures


def run_self_test() -> int:
    """Verify the checker detects low-contrast CSS tokens and SVG fills."""
    bad_css = """
    :root, [data-theme="light"] {
      --bg: #f2f1ee;
      --bg-raised: #faf9f7;
      --faint: rgba(16, 16, 20, 0.42);
      --invert-bg: #101014;
      --invert-fg: #f2f1ee;
      --invert-accent: #5eead4;
    }
    """
    css_failures = check_css_text("synthetic.css", bad_css)
    if not css_failures:
        print("SELF-TEST FAIL: expected low-contrast CSS token to fail", file=sys.stderr)
        return 1

    good_css = """
    :root, [data-theme="light"] {
      --bg: #f2f1ee;
      --bg-raised: #faf9f7;
      --faint: rgba(16, 16, 20, 0.60);
      --invert-bg: #101014;
      --invert-fg: #f2f1ee;
      --invert-accent: #5eead4;
    }
    """
    if check_css_text("synthetic-good.css", good_css):
        print("SELF-TEST FAIL: expected compliant CSS token to pass", file=sys.stderr)
        return 1

    bad_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40">'
        '<rect x="0" y="0" width="120" height="40" fill="#ecfdf5"/>'
        '<text x="60" y="24" font-size="10" fill="#1B9E77">24.80x</text>'
        "</svg>"
    )
    if not check_svg_text("synthetic.svg", bad_svg):
        print("SELF-TEST FAIL: expected low-contrast SVG text to fail", file=sys.stderr)
        return 1

    good_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40">'
        '<rect x="0" y="0" width="120" height="40" fill="#ecfdf5"/>'
        '<text x="60" y="24" font-size="10" fill="#117A5C">24.80x</text>'
        "</svg>"
    )
    if check_svg_text("synthetic-good.svg", good_svg):
        print("SELF-TEST FAIL: expected compliant SVG text to pass", file=sys.stderr)
        return 1

    print("CONTRAST_SELF_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify WCAG 2.2 AA color contrast for docs CSS tokens and SVG assets."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of tools/).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests verifying failure on sub-4.5:1 inputs.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    checked, failures = run_repo_checks(args.root.resolve())
    if checked == 0:
        print(f"CONTRAST_CHECK_ERROR: no CSS or SVG targets found under {args.root}", file=sys.stderr)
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
