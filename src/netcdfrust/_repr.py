"""Shared plain-text and escaped HTML inspection helpers for netcdf-rust containers."""

from __future__ import annotations

import html
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

MAX_ITEMS = 12
MAX_ATTR_LEN = 80

_STYLE = """<style>
.ncr-card {
  color-scheme: light dark;
  --ncr-muted: #525252;
  --ncr-closed-bg: #fde8e8;
  --ncr-closed-fg: #9b1c1c;
  font-family: var(--jp-ui-font-family, system-ui, -apple-system, sans-serif);
  font-size: 13px;
  line-height: 1.45;
  color: var(--jp-ui-font-color1, inherit);
  background: var(--jp-layout-color1, transparent);
  border: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.32));
  border-left: 3px solid var(--jp-brand-color1, #2b6cb0);
  border-radius: 6px;
  margin: 6px 0;
  max-width: 860px;
  overflow: hidden;
}
@media (prefers-color-scheme: dark) {
  .ncr-card {
    --ncr-muted: #b8b8b8;
    --ncr-closed-bg: #5c1212;
    --ncr-closed-fg: #fecaca;
  }
}
@supports (color: light-dark(#000, #fff)) {
  .ncr-card {
    --ncr-muted: light-dark(#525252, #b8b8b8);
    --ncr-closed-bg: light-dark(#fde8e8, #5c1212);
    --ncr-closed-fg: light-dark(#9b1c1c, #fecaca);
  }
}
.ncr-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 8px 12px;
  background: var(--jp-layout-color2, rgba(128, 128, 128, 0.08));
  border-bottom: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.24));
}
.ncr-title {
  font-weight: 600;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.ncr-subtitle {
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  opacity: 0.92;
}
.ncr-badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 10px;
  font-size: 11px;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  background: var(--jp-layout-color3, rgba(128, 128, 128, 0.16));
  color: var(--jp-ui-font-color1, inherit);
}
.ncr-badge-closed {
  background: var(--ncr-closed-bg);
  color: var(--ncr-closed-fg);
}
.ncr-body {
  padding: 8px 12px;
}
.ncr-kv {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 3px 14px;
  margin: 0 0 6px 0;
}
.ncr-kv dt {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--ncr-muted));
}
.ncr-kv dd {
  margin: 0;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.ncr-section {
  margin-top: 6px;
}
.ncr-section:first-child {
  margin-top: 0;
}
.ncr-section summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--ncr-muted));
  user-select: none;
}
.ncr-table-wrap {
  overflow-x: auto;
  max-width: 100%;
  margin-top: 4px;
}
.ncr-table-wrap:focus-visible {
  outline: 2px solid var(--jp-brand-color1, #2b6cb0);
  outline-offset: 2px;
  border-radius: 4px;
}
.ncr-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0;
  font-size: 12px;
}
.ncr-table th,
.ncr-table td {
  text-align: left;
  padding: 3px 8px;
  border-bottom: 1px solid var(--jp-border-color3, rgba(128, 128, 128, 0.18));
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.ncr-table th {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--ncr-muted));
}
.ncr-dims {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  margin-top: 4px;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  font-size: 12px;
}
.ncr-muted {
  color: var(--jp-ui-font-color2, var(--ncr-muted));
  font-style: italic;
}
</style>"""


def esc(value: Any) -> str:
    """HTML-escape any value with quotes escaped."""
    return html.escape(str(value), quote=True)


def format_attr_value(value: Any, *, max_len: int = MAX_ATTR_LEN) -> str:
    """Format an attribute value safely without reading remote/disk arrays."""
    if isinstance(value, bytes):
        text = repr(value[:max_len])
    elif isinstance(value, str):
        text = value.replace("\r\n", " ").replace("\n", " ")
    else:
        text = str(value).replace("\r\n", " ").replace("\n", " ")
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _strip_url_display_label(raw_url: str) -> str:
    """Return a concise, credential-free display label for a URL string."""
    import urllib.parse

    clean = raw_url.split("?", 1)[0].split("#", 1)[0]
    try:
        parts = urllib.parse.urlsplit(raw_url)
    except ValueError:
        parts = None

    if parts is not None and parts.scheme:
        if "://" in parts.path:
            prefix, _, _ = parts.path.partition("://")
            scheme_start = max(prefix.rfind("/"), prefix.rfind(":")) + 1
            return _strip_url_display_label(parts.path[scheme_start:])
        base = os.path.basename(parts.path.rstrip("/"))
        if base:
            return base
        try:
            host = parts.hostname
        except ValueError:
            host = None
        if host:
            label = f"[{host}]" if ":" in host else host
            try:
                port = parts.port
            except ValueError:
                port = None
            return f"{label}:{port}" if port is not None else label
        host_fallback = parts.netloc.rsplit("@", 1)[-1]
        if host_fallback:
            return host_fallback
        suffix = "/" if parts.path.startswith("/") else ""
        return f"{parts.scheme}://{suffix}"

    scheme, _, rest = clean.partition("://")
    authority, sep, url_path = rest.partition("/")
    if "://" in url_path:
        prefix, _, _ = url_path.partition("://")
        scheme_start = max(prefix.rfind("/"), prefix.rfind(":")) + 1
        return _strip_url_display_label(url_path[scheme_start:])
    base = os.path.basename(url_path.rstrip("/"))
    if base:
        return base
    host_fallback = authority.rsplit("@", 1)[-1]
    if host_fallback:
        return host_fallback
    if scheme:
        return f"{scheme}://{sep}"
    return "/" if sep else clean


_CHAIN_TARGET_RE = re.compile(r"(?:[A-Za-z][A-Za-z0-9+._-]*(?::(?://|:))|[/\\]|[A-Za-z]:[/\\])")


def _split_chained_uri(raw: str) -> list[str]:
    """Split an fsspec ``::``-chained URI only at top-level chain boundaries."""
    parts: list[str] = []
    start = 0
    bracket_depth = 0
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch in ("?", "#"):
            break
        elif bracket_depth == 0 and raw[i : i + 2] == "::":
            if _CHAIN_TARGET_RE.match(raw, i + 2):
                parts.append(raw[start:i])
                i += 2
                start = i
                continue
        i += 1
    parts.append(raw[start:])
    return parts


def _strip_chained_url_display_label(segments: Sequence[str]) -> str:
    """Return a concise, credential-free display label for chained fsspec URIs."""
    candidates: list[str] = []
    fallbacks: list[str] = []
    for seg in segments:
        if not seg:
            continue
        if "://" in seg:
            label = _strip_url_display_label(seg)
            if not label.endswith(("://", ":///")):
                candidates.append(label)
            else:
                fallbacks.append(label)
            continue
        clean_seg = seg.split("?", 1)[0].split("#", 1)[0]
        if "/" in clean_seg or "\\" in clean_seg:
            base = os.path.basename(clean_seg.rstrip("/\\"))
            if base:
                candidates.append(base.rsplit("@", 1)[-1])
                continue
        sanitized = clean_seg.rsplit("@", 1)[-1]
        if sanitized:
            fallbacks.append(sanitized)
    if candidates:
        return candidates[0]
    if fallbacks:
        return fallbacks[-1]
    return ""


def display_source_name(path: str | None) -> str | None:
    """Return a concise, credential-free display label for a file path or URI."""
    if not path:
        return None
    clean = path.split("?", 1)[0].split("#", 1)[0]
    if "::" in clean:
        segments = _split_chained_uri(path)
        if len(segments) > 1:
            return _strip_chained_url_display_label(segments) or None
    if "://" in path:
        return _strip_url_display_label(path)
    base = os.path.basename(clean.rstrip("/"))
    return base or clean


def format_bytes(n_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, int(n_bytes)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{n_bytes} B"


def format_value_list(values: Sequence[Any], *, max_items: int = MAX_ITEMS) -> str:
    """Format a bounded comma-separated summary of metadata values."""
    if not values:
        return "(none)"
    shown = [str(v) for v in values[:max_items]]
    if len(values) > max_items:
        shown.append(f"... (+{len(values) - max_items} more)")
    return ", ".join(shown)


def _render_html_shell(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Iterable[tuple[str, bool]] = (),
    body_html: str = "",
) -> str:
    badge_parts = []
    for text, is_closed in badges:
        cls = "ncr-badge ncr-badge-closed" if is_closed else "ncr-badge"
        badge_parts.append(f"<span class='{cls}'>{esc(text)}</span>")
    sub_html = f"<span class='ncr-subtitle'>{esc(subtitle)}</span>" if subtitle else ""
    body_block = f"<div class='ncr-body'>{body_html}</div>" if body_html else ""
    return (
        f"{_STYLE}<div class='ncr-card'>"
        f"<div class='ncr-header'><span class='ncr-title'>{esc(title)}</span>"
        f"{sub_html}{''.join(badge_parts)}</div>{body_block}</div>"
    )


def _render_html_table(
    heading: str,
    cols: Sequence[str],
    rows: Sequence[Sequence[Any]],
    total: int,
    *,
    open_by_default: bool = True,
) -> str:
    open_attr = " open" if open_by_default else ""
    if not rows:
        return (
            f"<details class='ncr-section'{open_attr}><summary>{esc(heading)}</summary>"
            "<div class='ncr-muted'>(empty)</div></details>"
        )
    head_cells = "".join(f"<th scope='col'>{esc(c)}</th>" for c in cols)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{esc(cell)}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    if total > len(rows):
        body_rows.append(
            f"<tr><td colspan='{len(cols)}' class='ncr-muted'>... ({total - len(rows)} more)</td></tr>"
        )
    return (
        f"<details class='ncr-section'{open_attr}><summary>{esc(heading)}</summary>"
        f"<div class='ncr-table-wrap' tabindex='0' role='region' aria-label='{esc(heading)}'>"
        f"<table class='ncr-table'><thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div></details>"
    )


def render_closed_text(title: str, subtitle: str | None = None) -> str:
    """Render a safe single-line plain-text summary for a closed handle."""
    sub = f" {subtitle!r}" if subtitle else ""
    return f"<{title}{sub} [CLOSED]>"


def render_closed_html(title: str, subtitle: str | None = None) -> str:
    """Render a safe escaped HTML card for a closed handle."""
    return _render_html_shell(
        title,
        subtitle=subtitle,
        badges=[("CLOSED", True)],
        body_html="<div class='ncr-muted'>Handle is closed.</div>",
    )


def render_schema_text(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Sequence[str] = (),
    dims: Sequence[tuple[str, int, bool]] = (),
    variables: Sequence[tuple[str, tuple[str, ...], tuple[int, ...], str]] = (),
    groups: Sequence[str] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render a multi-line plain-text schema summary for a NetCDF dataset or group."""
    sub = f" {subtitle!r}" if subtitle else ""
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    lines = [f"<{title}{sub}{badge_str} (dims={len(dims)}, vars={len(variables)}, groups={len(groups)})>"]
    if dims:
        shown = [
            f"{name}={size} (unlimited)" if is_unlim else f"{name}={size}"
            for name, size, is_unlim in dims[:max_items]
        ]
        if len(dims) > max_items:
            shown.append(f"... ({len(dims) - max_items} more)")
        lines.append(f"  Dimensions: {', '.join(shown)}")
    if variables:
        lines.append("  Variables:")
        for vname, vdims, vshape, vdtype in variables[:max_items]:
            dim_sig = ", ".join(vdims)
            lines.append(f"    {vname}({dim_sig})  {vdtype}  shape={vshape}")
        if len(variables) > max_items:
            lines.append(f"    ... ({len(variables) - max_items} more)")
    if groups:
        shown_g = list(groups[:max_items])
        if len(groups) > max_items:
            shown_g.append(f"... ({len(groups) - max_items} more)")
        lines.append(f"  Groups: {', '.join(shown_g)}")
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        lines.append("  Attributes:")
        for ak, av in attr_items[:max_items]:
            lines.append(f"    {ak}: {format_attr_value(av)}")
        if len(attr_items) > max_items:
            lines.append(f"    ... ({len(attr_items) - max_items} more)")
    return "\n".join(lines)


def render_schema_html(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Sequence[str] = (),
    dims: Sequence[tuple[str, int, bool]] = (),
    variables: Sequence[tuple[str, tuple[str, ...], tuple[int, ...], str]] = (),
    groups: Sequence[str] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render an escaped HTML inspection card for a NetCDF dataset or group."""
    all_badges: list[tuple[str, bool]] = [(b, False) for b in badges]
    all_badges.extend(
        [
            (f"dims={len(dims)}", False),
            (f"vars={len(variables)}", False),
        ]
    )
    if groups:
        all_badges.append((f"groups={len(groups)}", False))

    sections: list[str] = []
    if dims:
        dim_spans = []
        for name, size, is_unlim in dims[:max_items]:
            suffix = " (unlimited)" if is_unlim else ""
            dim_spans.append(f"<span><strong>{esc(name)}</strong>: {esc(size)}{esc(suffix)}</span>")
        if len(dims) > max_items:
            dim_spans.append(f"<span class='ncr-muted'>... ({len(dims) - max_items} more)</span>")
        sections.append(
            f"<details class='ncr-section' open><summary>Dimensions ({len(dims)})</summary>"
            f"<div class='ncr-dims'>{''.join(dim_spans)}</div></details>"
        )
    if variables:
        var_rows = [
            (vname, f"({', '.join(vdims)})", str(vshape), vdtype)
            for vname, vdims, vshape, vdtype in variables[:max_items]
        ]
        sections.append(
            _render_html_table(
                f"Variables ({len(variables)})",
                ("name", "dims", "shape", "dtype"),
                var_rows,
                len(variables),
            )
        )
    if groups:
        grp_rows = [(g,) for g in groups[:max_items]]
        sections.append(_render_html_table(f"Groups ({len(groups)})", ("group",), grp_rows, len(groups)))
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        attr_rows = [(ak, format_attr_value(av)) for ak, av in attr_items[:max_items]]
        sections.append(
            _render_html_table(
                f"Attributes ({len(attr_items)})",
                ("attribute", "value"),
                attr_rows,
                len(attr_items),
                open_by_default=len(variables) <= 4,
            )
        )
    if not sections:
        sections.append("<div class='ncr-muted'>(empty)</div>")
    return _render_html_shell(
        title,
        subtitle=subtitle,
        badges=all_badges,
        body_html="".join(sections),
    )


def render_variable_text(
    title: str,
    name: str,
    *,
    dims: Sequence[str] = (),
    shape: tuple[int, ...] = (),
    dtype: str = "",
    extra: Sequence[tuple[str, Any]] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render a multi-line plain-text summary for a variable or HDF5 dataset."""
    dim_part = f" dims={tuple(dims)}" if dims else ""
    lines = [f"<{title} {name!r}{dim_part} shape={shape} dtype={dtype}>"]
    for key, val in extra:
        lines.append(f"  {key}: {format_attr_value(val)}")
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        lines.append("  Attributes:")
        for ak, av in attr_items[:max_items]:
            lines.append(f"    {ak}: {format_attr_value(av)}")
        if len(attr_items) > max_items:
            lines.append(f"    ... ({len(attr_items) - max_items} more)")
    return "\n".join(lines)


def render_variable_html(
    title: str,
    name: str,
    *,
    dims: Sequence[str] = (),
    shape: tuple[int, ...] = (),
    dtype: str = "",
    extra: Sequence[tuple[str, Any]] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render an escaped HTML card for a variable or HDF5 dataset."""
    badges: list[tuple[str, bool]] = [(dtype, False), (f"shape={shape}", False)]
    meta_rows: list[tuple[str, str]] = []
    if dims:
        meta_rows.append(("dimensions", f"({', '.join(dims)})"))
    meta_rows.append(("shape", str(shape)))
    meta_rows.append(("dtype", dtype))
    for key, val in extra:
        meta_rows.append((key, format_attr_value(val)))
    sections = [_render_html_table("Schema", ("property", "value"), meta_rows, len(meta_rows))]
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        attr_rows = [(ak, format_attr_value(av)) for ak, av in attr_items[:max_items]]
        sections.append(
            _render_html_table(
                f"Attributes ({len(attr_items)})",
                ("attribute", "value"),
                attr_rows,
                len(attr_items),
            )
        )
    return _render_html_shell(title, subtitle=name, badges=badges, body_html="".join(sections))


def render_h5_group_text(
    title: str,
    subtitle: str,
    *,
    badges: Sequence[str] = (),
    datasets: Sequence[tuple[str, tuple[int, ...], str]] = (),
    groups: Sequence[tuple[str, int]] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render a multi-line plain-text summary for an HDF5 file or group."""
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    lines = [f"<{title} {subtitle!r}{badge_str} (datasets={len(datasets)}, groups={len(groups)})>"]
    if datasets:
        lines.append("  Datasets:")
        for dname, dshape, ddtype in datasets[:max_items]:
            lines.append(f"    {dname}  {ddtype}  shape={dshape}")
        if len(datasets) > max_items:
            lines.append(f"    ... ({len(datasets) - max_items} more)")
    if groups:
        lines.append("  Groups:")
        for gname, count in groups[:max_items]:
            lines.append(f"    {gname}/ ({count} members)")
        if len(groups) > max_items:
            lines.append(f"    ... ({len(groups) - max_items} more)")
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        lines.append("  Attributes:")
        for ak, av in attr_items[:max_items]:
            lines.append(f"    {ak}: {format_attr_value(av)}")
        if len(attr_items) > max_items:
            lines.append(f"    ... ({len(attr_items) - max_items} more)")
    return "\n".join(lines)


def render_h5_group_html(
    title: str,
    subtitle: str,
    *,
    badges: Sequence[str] = (),
    datasets: Sequence[tuple[str, tuple[int, ...], str]] = (),
    groups: Sequence[tuple[str, int]] = (),
    attrs: Mapping[str, Any] | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render an escaped HTML card for an HDF5 file or group."""
    all_badges: list[tuple[str, bool]] = [(b, False) for b in badges]
    all_badges.append((f"datasets={len(datasets)}", False))
    if groups:
        all_badges.append((f"groups={len(groups)}", False))
    sections: list[str] = []
    if datasets:
        ds_rows = [(dname, str(dshape), ddtype) for dname, dshape, ddtype in datasets[:max_items]]
        sections.append(
            _render_html_table(
                f"Datasets ({len(datasets)})",
                ("name", "shape", "dtype"),
                ds_rows,
                len(datasets),
            )
        )
    if groups:
        grp_rows = [(gname, f"{count} members") for gname, count in groups[:max_items]]
        sections.append(
            _render_html_table(f"Groups ({len(groups)})", ("group", "members"), grp_rows, len(groups))
        )
    attr_items = list(attrs.items()) if attrs else []
    if attr_items:
        attr_rows = [(ak, format_attr_value(av)) for ak, av in attr_items[:max_items]]
        sections.append(
            _render_html_table(
                f"Attributes ({len(attr_items)})",
                ("attribute", "value"),
                attr_rows,
                len(attr_items),
                open_by_default=len(datasets) <= 4,
            )
        )
    if not sections:
        sections.append("<div class='ncr-muted'>(empty)</div>")
    return _render_html_shell(
        title,
        subtitle=subtitle,
        badges=all_badges,
        body_html="".join(sections),
    )


def render_summary_text(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Sequence[str] = (),
    fields: Sequence[tuple[str, Any]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
    empty_note: str | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render a lightweight plain-text key-value and optional table summary."""
    sub = f" {subtitle!r}" if subtitle else ""
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    lines = [f"<{title}{sub}{badge_str}>"]
    if fields:
        width = max(len(k) for k, _ in fields)
        for key, val in fields:
            lines.append(f"  {key:<{width}} : {format_attr_value(val)}")
    if table is not None:
        heading, _cols, rows, total = table
        lines.append(f"  {heading}:")
        if not rows:
            lines.append(f"    {empty_note or '(empty)'}")
        else:
            shown = rows[:max_items]
            for row in shown:
                lines.append("    " + "  ".join(format_attr_value(cell) for cell in row))
            if total > len(shown):
                lines.append(f"    ... ({total - len(shown)} more)")
    elif empty_note and not fields:
        lines.append(f"  {empty_note}")
    return "\n".join(lines)


def render_summary_html(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Sequence[str] = (),
    fields: Sequence[tuple[str, Any]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
    empty_note: str | None = None,
    max_items: int = MAX_ITEMS,
) -> str:
    """Render a lightweight escaped HTML card for key-value metadata and optional tables."""
    parts: list[str] = []
    if fields:
        kv_items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(format_attr_value(v))}</dd>" for k, v in fields)
        parts.append(f"<dl class='ncr-kv'>{kv_items}</dl>")
    if table is not None:
        heading, cols, rows, total = table
        capped_rows = [tuple(format_attr_value(cell) for cell in row) for row in rows[:max_items]]
        if not capped_rows and empty_note:
            parts.append(
                f"<details class='ncr-section' open><summary>{esc(heading)}</summary>"
                f"<div class='ncr-muted'>{esc(empty_note)}</div></details>"
            )
        else:
            parts.append(_render_html_table(heading, cols, capped_rows, total))
    elif empty_note and not fields:
        parts.append(f"<div class='ncr-muted'>{esc(empty_note)}</div>")
    if not parts:
        parts.append("<div class='ncr-muted'>(empty)</div>")
    return _render_html_shell(
        title,
        subtitle=subtitle,
        badges=[(b, False) for b in badges],
        body_html="".join(parts),
    )
