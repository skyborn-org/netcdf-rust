"""Clean-room pure-stdlib terminal console mini-engine with TrueColor/256/16/ASCII fallback."""

from __future__ import annotations

import os
import shutil
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import IO, Protocol


class ColorDepth(IntEnum):
    NONE = 0
    ANSI16 = 1
    COLOR256 = 2
    TRUECOLOR = 3


@dataclass(frozen=True)
class Style:
    fg: str | None = None
    bold: bool = False
    dim: bool = False
    italic: bool = False


PALETTE: dict[str, Style] = {
    "heading": Style("#e6edf3", bold=True),
    "body": Style("#c9d1d9"),
    "dim": Style("#7d8590"),
    "border": Style("#3a4450"),
    "dim_axis": Style("#79a8ff"),
    "coord": Style("#5ad1e6"),
    "dtype": Style("#5ad1e6"),
    "shape": Style("#5ad1e6"),
    "data_var": Style("#6fdc8c"),
    "storage": Style("#6fdc8c"),
    "healthy": Style("#6fdc8c"),
    "attr": Style("#e8b25d"),
    "unlimited": Style("#e8b25d", bold=True),
    "cf": Style("#e8b25d"),
    "group": Style("#b48cff"),
    "error": Style("#ff7b72", bold=True),
}

_ANSI16_RGB: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (30, (0, 0, 0)),
    (31, (170, 0, 0)),
    (32, (0, 170, 0)),
    (33, (170, 85, 0)),
    (34, (0, 0, 170)),
    (35, (170, 0, 170)),
    (36, (0, 170, 170)),
    (37, (170, 170, 170)),
    (90, (85, 85, 85)),
    (91, (255, 85, 85)),
    (92, (85, 255, 85)),
    (93, (255, 255, 85)),
    (94, (85, 85, 255)),
    (95, (255, 85, 255)),
    (96, (85, 255, 255)),
    (97, (255, 255, 255)),
)
_CUBE_LEVELS = (0, 95, 135, 175, 215, 255)


def _resolve_style(style: Style | str | None) -> Style | None:
    if style is None or isinstance(style, Style):
        return style
    if style in PALETTE:
        return PALETTE[style]
    return Style(fg=style) if style.startswith("#") and len(style) == 7 else None


def _dist_sq(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def _rgb_to_ansi256(rgb: tuple[int, int, int]) -> int:
    ri = min(range(6), key=lambda i: abs(_CUBE_LEVELS[i] - rgb[0]))
    gi = min(range(6), key=lambda i: abs(_CUBE_LEVELS[i] - rgb[1]))
    bi = min(range(6), key=lambda i: abs(_CUBE_LEVELS[i] - rgb[2]))
    cube_rgb = (_CUBE_LEVELS[ri], _CUBE_LEVELS[gi], _CUBE_LEVELS[bi])
    gray_i = max(0, min(23, round(((rgb[0] + rgb[1] + rgb[2]) // 3 - 8) / 10)))
    gv = 8 + 10 * gray_i
    return (
        232 + gray_i if _dist_sq(rgb, (gv, gv, gv)) < _dist_sq(rgb, cube_rgb) else 16 + 36 * ri + 6 * gi + bi
    )


def _style_sgr(style: Style | None, depth: ColorDepth) -> str:
    if style is None or depth == ColorDepth.NONE:
        return ""
    codes = [c for c, flag in (("1", style.bold), ("2", style.dim), ("3", style.italic)) if flag]
    if style.fg and style.fg.startswith("#") and len(style.fg) == 7:
        rgb = (int(style.fg[1:3], 16), int(style.fg[3:5], 16), int(style.fg[5:7], 16))
        if depth == ColorDepth.TRUECOLOR:
            codes.append(f"38;2;{rgb[0]};{rgb[1]};{rgb[2]}")
        elif depth == ColorDepth.COLOR256:
            codes.append(f"38;5;{_rgb_to_ansi256(rgb)}")
        else:
            codes.append(str(min(_ANSI16_RGB, key=lambda item: _dist_sq(rgb, item[1]))[0]))
    return f"\x1b[{';'.join(codes)}m" if codes else ""


def char_width(ch: str) -> int:
    code = ord(ch)
    if (
        code < 32
        or code == 0x7F
        or unicodedata.combining(ch)
        or unicodedata.category(ch) in ("Mn", "Me", "Cf")
    ):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def cell_len(text: str) -> int:
    return sum(char_width(ch) for ch in text)


def _split_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch == " ":
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            tokens.append(" ")
        elif ch in ("_", "-", "/", ",", ":", ".", "=", ";", "|"):
            buf.append(ch)
            tokens.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _take_cells_prefix(text: str, start: int, width: int) -> tuple[int, int]:
    """Return ``(end_idx, cell_width)`` for the longest prefix of ``text[start:]`` fitting ``width``."""
    cur_w = 0
    end = start
    n = len(text)
    while end < n:
        cw = char_width(text[end])
        if end > start and cur_w + cw > width:
            break
        cur_w += cw
        end += 1
    return end, cur_w


def _slice_by_cells(text: str, width: int) -> list[str]:
    if not text:
        return [""]
    parts: list[str] = []
    pos, n = 0, len(text)
    while pos < n:
        end, _ = _take_cells_prefix(text, pos, width)
        parts.append(text[pos:end])
        pos = end
    return parts


class Text:
    """Style-preserving span sequence with cell-exact soft wrapping."""

    def __init__(self, text: str = "", style: Style | str | None = None) -> None:
        self.spans: list[tuple[str, Style | None]] = []
        if text:
            self.append(text, style)

    def append(self, text: str, style: Style | str | None = None) -> Text:
        if not text:
            return self
        resolved = _resolve_style(style)
        if self.spans and self.spans[-1][1] == resolved:
            self.spans[-1] = (self.spans[-1][0] + text, resolved)
        else:
            self.spans.append((text, resolved))
        return self

    def cell_len(self) -> int:
        return sum(cell_len(s) for s, _ in self.spans)

    def plain(self) -> str:
        return "".join(s for s, _ in self.spans)

    def wrap(self, width: int, hanging_indent: int = 0) -> list[Text]:
        width = max(4, width)
        eff_indent = min(max(0, hanging_indent), max(0, width - 4))
        raw_lines: list[list[tuple[str, Style | None]]] = [[]]
        for seg, st in self.spans:
            for idx, part in enumerate(seg.split("\n")):
                if idx > 0:
                    raw_lines.append([])
                if part:
                    raw_lines[-1].append((part, st))

        out: list[Text] = []
        for raw in raw_lines:
            if not raw:
                out.append(Text())
                continue
            pieces = [(tok, st) for seg, st in raw for tok in _split_tokens(seg)]
            cur, cur_w, line_idx = Text(), 0, 0
            for tok, st in pieces:
                tw = cell_len(tok)
                line_floor = eff_indent if line_idx > 0 else 0
                if cur_w == line_floor and tok == " " and line_idx > 0:
                    continue
                if cur_w > line_floor and cur_w + tw <= width:
                    cur.append(tok, st)
                    cur_w += tw
                    continue
                if cur_w > line_floor:
                    out.append(cur)
                    line_idx += 1
                    cur = Text(" " * eff_indent) if eff_indent else Text()
                    cur_w = eff_indent
                    if tok == " ":
                        continue
                pos, n_tok, rem_w = 0, len(tok), tw
                while pos < n_tok:
                    avail = width - cur_w
                    if rem_w <= avail:
                        cur.append(tok[pos:] if pos else tok, st)
                        cur_w += rem_w
                        break
                    if avail <= 0 or (cur_w > (eff_indent if line_idx > 0 else 0) and avail < 4):
                        out.append(cur)
                        line_idx += 1
                        cur = Text(" " * eff_indent) if eff_indent else Text()
                        cur_w = eff_indent
                        avail = width - cur_w
                    end, chunk_w = _take_cells_prefix(tok, pos, max(1, avail))
                    cur.append(tok[pos:end], st)
                    cur_w += chunk_w
                    pos = end
                    rem_w -= chunk_w
                    if pos < n_tok:
                        out.append(cur)
                        line_idx += 1
                        cur = Text(" " * eff_indent) if eff_indent else Text()
                        cur_w = eff_indent
            out.append(cur)
        return out

    def render(self, depth: ColorDepth, pad_to: int | None = None) -> str:
        buf: list[str] = []
        used = 0
        for seg, st in self.spans:
            used += cell_len(seg)
            sgr = _style_sgr(st, depth)
            buf.append(f"{sgr}{seg}\x1b[0m" if sgr else seg)
        if pad_to is not None and used < pad_to:
            buf.append(" " * (pad_to - used))
        return "".join(buf)


@dataclass(frozen=True)
class BoxChars:
    tl: str
    h: str
    tr: str
    v: str
    bl: str
    br: str


SQUARE_BOX = BoxChars("┌", "─", "┐", "│", "└", "┘")
ASCII_BOX = BoxChars("+", "-", "+", "|", "+", "+")


class Renderable(Protocol):
    def render_lines(self, console: Console, width: int) -> list[str]: ...


class Console:
    """Terminal capability detector and renderer."""

    def __init__(
        self,
        *,
        file: IO[str] | None = None,
        width: int | None = None,
        color_mode: str = "auto",
        plain: bool = False,
    ) -> None:
        self.file = sys.stdout if file is None else file
        self.plain = bool(plain)
        self.color_mode = color_mode
        self.color_depth = self._detect_color_depth()
        self.use_unicode = (not self.plain) and (
            "utf" in (getattr(self.file, "encoding", None) or sys.stdout.encoding or "utf-8").lower()
        )
        self.box = SQUARE_BOX if self.use_unicode else ASCII_BOX
        self.width = (
            max(24, int(width))
            if width is not None
            else max(24, shutil.get_terminal_size(fallback=(100, 24)).columns)
        )

    def _detect_color_depth(self) -> ColorDepth:
        if self.plain or self.color_mode == "never":
            return ColorDepth.NONE
        no_color = os.environ.get("NO_COLOR", "") != ""
        force_color = os.environ.get("FORCE_COLOR", "") not in ("", "0")
        term = os.environ.get("TERM", "").lower()
        colorterm = os.environ.get("COLORTERM", "").lower()
        is_tty = bool(getattr(self.file, "isatty", lambda: False)())
        if self.color_mode == "auto" and (no_color or term == "dumb" or (not is_tty and not force_color)):
            return ColorDepth.NONE
        if "truecolor" in colorterm or "24bit" in colorterm:
            return ColorDepth.TRUECOLOR
        return ColorDepth.COLOR256 if "256color" in term else ColorDepth.ANSI16

    def render(self, *items: Renderable | Text) -> str:
        lines: list[str] = []
        for item in items:
            if isinstance(item, Text):
                lines.extend(w.render(self.color_depth) for w in item.wrap(self.width))
            else:
                lines.extend(item.render_lines(self, self.width))
        return "\n".join(lines) + ("\n" if lines else "")


@dataclass
class Column:
    header: str
    style: str | None = None
    no_wrap: bool = False
    min_width: int = 8


class Table:
    """Content-first table that never truncates identifiers or numeric values."""

    def __init__(self, columns: list[Column], rows: list[list[Text]], gap: int = 2) -> None:
        self.columns, self.rows, self.gap = columns, rows, gap

    def render_texts(self, width: int) -> list[Text]:
        if not self.rows:
            return [Text("(none)", "dim")]
        ncols = len(self.columns)
        nat = [cell_len(col.header) for col in self.columns]
        for row in self.rows:
            for i, cell in enumerate(row):
                nat[i] = max(nat[i], max((cell_len(ln) for ln in cell.plain().splitlines()), default=0))
        gutters = self.gap * max(0, ncols - 1)
        min_needed = sum(
            nat[i] if col.no_wrap else min(nat[i], col.min_width) for i, col in enumerate(self.columns)
        )
        if min_needed + gutters > width:
            return self._render_stacked(width)
        widths = list(nat)
        excess = sum(widths) + gutters - width
        flex_idx = [i for i, col in enumerate(self.columns) if not col.no_wrap]
        while excess > 0 and any(widths[i] > self.columns[i].min_width for i in flex_idx):
            widest = max(flex_idx, key=lambda i: widths[i] - self.columns[i].min_width)
            if widths[widest] <= self.columns[widest].min_width:
                break
            widths[widest] -= 1
            excess -= 1
        out: list[Text] = []
        hdr, sep = Text(), Text()
        for i, col in enumerate(self.columns):
            if i > 0:
                hdr.append(" " * self.gap)
                sep.append(" " * self.gap)
            hdr.append(col.header, "heading")
            sep.append("-" * widths[i], "border")
            if i < ncols - 1:
                hdr.append(" " * max(0, widths[i] - cell_len(col.header)))
        out.extend((hdr, sep))
        for row in self.rows:
            wrapped = [[row[i]] if self.columns[i].no_wrap else row[i].wrap(widths[i]) for i in range(ncols)]
            for ln_i in range(max(len(c) for c in wrapped)):
                line = Text()
                for col_i in range(ncols):
                    if col_i > 0:
                        line.append(" " * self.gap)
                    cell_line = wrapped[col_i][ln_i] if ln_i < len(wrapped[col_i]) else Text()
                    for seg, st in cell_line.spans:
                        line.append(seg, st)
                    if col_i < ncols - 1:
                        line.append(" " * max(0, widths[col_i] - cell_line.cell_len()))
                out.append(line)
        return out

    def _render_stacked(self, width: int) -> list[Text]:
        out: list[Text] = []
        for idx, row in enumerate(self.rows):
            if idx > 0:
                out.append(Text())
            cur, cur_w = Text(), 0
            for col_i, col in enumerate(self.columns):
                if not col.no_wrap:
                    continue
                cw = row[col_i].cell_len()
                sep_w = 2 if cur_w > 0 else 0
                if cur_w > 0 and cur_w + sep_w + cw > width:
                    out.append(cur)
                    cur, cur_w = Text("  "), 2
                    sep_w = 0
                if cur_w + sep_w + cw <= width:
                    if sep_w:
                        cur.append("  ")
                    for seg, st in row[col_i].spans:
                        cur.append(seg, st)
                    cur_w += sep_w + cw
                else:
                    if cur_w > 0:
                        out.append(cur)
                    wrapped = row[col_i].wrap(width, hanging_indent=2)
                    out.extend(wrapped[:-1])
                    cur = wrapped[-1]
                    cur_w = cur.cell_len()
            if cur.spans:
                out.append(cur)
            for col_i, col in enumerate(self.columns):
                if col.no_wrap or not row[col_i].plain().strip():
                    continue
                item = Text("  ").append(f"{col.header}: ", "dim")
                for seg, st in row[col_i].spans:
                    item.append(seg, st)
                out.extend(item.wrap(width, hanging_indent=4 + cell_len(col.header)))
        return out

    def render_lines(self, console: Console, width: int) -> list[str]:
        return [t.render(console.color_depth) for t in self.render_texts(width)]


@dataclass
class TreeNode:
    label: Text
    children: list[TreeNode] = field(default_factory=list)


class Tree:
    """Hierarchical group tree using Unicode or ASCII branch guides."""

    def __init__(self, roots: list[TreeNode]) -> None:
        self.roots = roots

    def render_texts(self, width: int, *, use_unicode: bool = True) -> list[Text]:
        branch = ("├── ", "└── ", "│   ", "    ") if use_unicode else ("+-- ", "\\-- ", "|   ", "    ")
        out: list[Text] = []

        def _walk(nodes: list[TreeNode], prefix: str) -> None:
            for idx, node in enumerate(nodes):
                is_last = idx == len(nodes) - 1
                head_pre = prefix + (branch[1] if is_last else branch[0])
                cont_pre = prefix + (branch[3] if is_last else branch[2])
                for w_idx, w_line in enumerate(node.label.wrap(max(8, width - cell_len(head_pre)))):
                    line = Text(head_pre if w_idx == 0 else cont_pre, "border")
                    for seg, st in w_line.spans:
                        line.append(seg, st)
                    out.append(line)
                _walk(node.children, cont_pre)

        _walk(self.roots, "")
        return out

    def render_lines(self, console: Console, width: int) -> list[str]:
        return [
            t.render(console.color_depth) for t in self.render_texts(width, use_unicode=console.use_unicode)
        ]


class Panel:
    """Boxed panel with embedded top-border title/badge and exact right-border alignment."""

    def __init__(
        self,
        body: Sequence[Text | Table | Tree],
        *,
        title: str = "",
        badge: str | None = None,
        badge_style: str = "coord",
    ) -> None:
        self.body, self.title, self.badge, self.badge_style = body, title, badge, badge_style

    def render_lines(self, console: Console, width: int) -> list[str]:
        box, depth = console.box, console.color_depth
        inner_w = max(8, width - 4)
        total_w = inner_w + 4
        title_part = f" {self.title} " if self.title else ""
        badge_part = f" [{self.badge}] " if self.badge else ""
        title_inline = bool(title_part) and (3 + cell_len(title_part) + 1 <= total_w)
        eff_title = title_part if title_inline else ""
        min_b = (
            2
            + (1 + cell_len(eff_title) if eff_title else 0)
            + (cell_len(badge_part) + 1 if badge_part else 0)
        )
        badge_inline = bool(badge_part) and min_b + 1 <= total_w

        top = Text(box.tl, "border")
        if eff_title:
            top.append(box.h, "border").append(eff_title, "heading")
        used = 1 + (1 + cell_len(eff_title) if eff_title else 0)
        if badge_inline:
            fill = max(1, total_w - used - cell_len(badge_part) - 2)
            top.append(box.h * fill, "border").append(badge_part, self.badge_style).append(box.h, "border")
        else:
            top.append(box.h * max(0, total_w - used - 1), "border")
        top.append(box.tr, "border")

        lines = [top.render(depth)]
        left_b, right_b = Text(f"{box.v} ", "border").render(depth), Text(f" {box.v}", "border").render(depth)
        extras: list[Text] = []
        if self.title and not title_inline:
            extras.append(Text(self.title, "heading"))
        if self.badge and not badge_inline:
            extras.append(Text(f"[{self.badge}]", self.badge_style))
        for extra in extras:
            lines.extend(f"{left_b}{w.render(depth, pad_to=inner_w)}{right_b}" for w in extra.wrap(inner_w))
        for item in self.body:
            if isinstance(item, Table):
                t_lines = item.render_texts(inner_w)
            elif isinstance(item, Tree):
                t_lines = item.render_texts(inner_w, use_unicode=console.use_unicode)
            else:
                t_lines = item.wrap(inner_w, hanging_indent=2)
            lines.extend(f"{left_b}{tl.render(depth, pad_to=inner_w)}{right_b}" for tl in t_lines)
        lines.append(Text(box.bl + box.h * (total_w - 2) + box.br, "border").render(depth))
        return lines
