"""Pure-Python SVG chart generation for histograms, bar charts, and heatmaps."""

from __future__ import annotations

import html
import math


def _format_tick(value: float) -> str:
    """Format numeric axis tick labels compactly."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10 or value == 0:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _truncate(text: str, max_len: int = 18) -> str:
    """Truncate long labels safely for chart axes."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def render_histogram_svg(
    title: str,
    values: list[float],
    *,
    bins: int | None = None,
    width: int = 560,
    height: int = 300,
) -> str:
    """Render a crisp SVG histogram for numeric values."""
    safe_title = html.escape(title)
    if not values:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{safe_title}">'
            f'<rect width="{width}" height="{height}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
            f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" '
            f'font-family="system-ui, sans-serif" font-size="14" fill="#64748b">'
            f"No numeric data available for {safe_title}</text></svg>"
        )

    min_v = min(values)
    max_v = max(values)
    n = len(values)
    num_bins = bins if bins is not None else max(5, min(15, math.ceil(math.log2(n) + 1)))

    if min_v == max_v:
        counts = [n]
        edges = [min_v - 0.5, max_v + 0.5]
        num_bins = 1
    else:
        step = (max_v - min_v) / num_bins
        edges = [min_v + i * step for i in range(num_bins + 1)]
        counts = [0] * num_bins
        for val in values:
            idx = min(num_bins - 1, int((val - min_v) / step))
            counts[idx] += 1

    pad_left, pad_right, pad_top, pad_bottom = 56, 24, 44, 48
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    max_count = max(counts) or 1
    bar_w = plot_w / num_bins

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{safe_title}">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_left}" y="26" font-family="system-ui, sans-serif" font-size="15" '
        f'font-weight="600" fill="#0f172a">{safe_title} (n={n})</text>',
    ]

    for tick_idx in range(5):
        frac = tick_idx / 4
        y = pad_top + plot_h - frac * plot_h
        tick_val = int(round(frac * max_count))
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#64748b">{tick_val}</text>'
        )

    for idx, count in enumerate(counts):
        bh = (count / max_count) * plot_h
        bx = pad_left + idx * bar_w + 2
        by = pad_top + plot_h - bh
        bw = max(4.0, bar_w - 4)
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="3" fill="#2563eb" opacity="0.88">'
            f"<title>[{_format_tick(edges[idx])}, {_format_tick(edges[idx + 1])}]: {count}</title></rect>"
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{width - pad_right}" '
        f'y2="{pad_top + plot_h}" stroke="#94a3b8"/>'
    )
    parts.append(
        f'<text x="{pad_left}" y="{height - 16}" font-family="system-ui, sans-serif" '
        f'font-size="11" fill="#475569">{_format_tick(edges[0])}</text>'
    )
    mid_edge = edges[len(edges) // 2]
    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{_format_tick(mid_edge)}</text>'
    )
    parts.append(
        f'<text x="{width - pad_right}" y="{height - 16}" text-anchor="end" '
        f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{_format_tick(edges[-1])}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_bar_chart_svg(
    title: str,
    items: list[tuple[str, int]],
    *,
    max_bars: int = 8,
    width: int = 560,
) -> str:
    """Render a horizontal SVG bar chart for top categorical frequencies."""
    safe_title = html.escape(title)
    display_items = items[:max_bars]
    row_h = 30
    pad_left, pad_right, pad_top, pad_bottom = 150, 56, 44, 20
    height = max(160, pad_top + pad_bottom + len(display_items) * row_h)

    if not display_items:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{safe_title}">'
            f'<rect width="{width}" height="{height}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
            f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" '
            f'font-family="system-ui, sans-serif" font-size="14" fill="#64748b">'
            f"No categorical values for {safe_title}</text></svg>"
        )

    plot_w = width - pad_left - pad_right
    max_count = max(count for _, count in display_items) or 1

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{safe_title}">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="20" y="26" font-family="system-ui, sans-serif" font-size="15" '
        f'font-weight="600" fill="#0f172a">{safe_title}</text>',
    ]

    for idx, (label, count) in enumerate(display_items):
        y = pad_top + idx * row_h
        bw = (count / max_count) * plot_w
        safe_label = html.escape(_truncate(label, 20))
        parts.append(
            f'<text x="{pad_left - 10}" y="{y + 16}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="12" fill="#334155">{safe_label}</text>'
        )
        parts.append(
            f'<rect x="{pad_left}" y="{y + 3}" width="{max(2.0, bw):.1f}" height="20" '
            f'rx="4" fill="#0ea5e9" opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{pad_left + bw + 6:.1f}" y="{y + 16}" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{count}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _correlation_color(r: float | None) -> str:
    """Map correlation coefficient [-1, 1] to a diverging blue/white/coral hex color."""
    if r is None:
        return "#f1f5f9"
    if r >= 0:
        intensity = min(1.0, r)
        red = int(255 - intensity * (255 - 37))
        green = int(255 - intensity * (255 - 99))
        blue = int(255 - intensity * (255 - 235))
        return f"#{red:02x}{green:02x}{blue:02x}"
    intensity = min(1.0, abs(r))
    red = int(255 - intensity * (255 - 220))
    green = int(255 - intensity * (255 - 38))
    blue = int(255 - intensity * (255 - 38))
    return f"#{red:02x}{green:02x}{blue:02x}"


def render_correlation_heatmap_svg(
    columns: list[str],
    matrix: list[list[float | None]],
    *,
    cell_size: int = 64,
) -> str:
    """Render an annotated SVG correlation matrix heatmap for numeric columns."""
    if not columns:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 120" '
            'role="img" aria-label="Correlation Heatmap">'
            '<rect width="420" height="120" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
            '<text x="210" y="64" text-anchor="middle" font-family="system-ui, sans-serif" '
            'font-size="13" fill="#64748b">No numeric columns available for correlation.</text></svg>'
        )

    n = len(columns)
    pad_left = 120
    pad_top = 80
    pad_right = 24
    pad_bottom = 24
    width = pad_left + n * cell_size + pad_right
    height = pad_top + n * cell_size + pad_bottom

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Pearson Correlation Matrix">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="20" y="28" font-family="system-ui, sans-serif" font-size="15" '
        'font-weight="600" fill="#0f172a">Pearson Correlation Matrix</text>',
    ]

    for idx, col in enumerate(columns):
        label = html.escape(_truncate(col, 14))
        cx = pad_left + idx * cell_size + cell_size / 2
        cy = pad_top + idx * cell_size + cell_size / 2 + 4
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_top - 10}" text-anchor="middle" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#334155">{label}</text>'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{cy:.1f}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#334155">{label}</text>'
        )

    for i in range(n):
        for j in range(n):
            val = matrix[i][j]
            x = pad_left + j * cell_size
            y = pad_top + i * cell_size
            fill = _correlation_color(val)
            text_color = "#ffffff" if val is not None and abs(val) >= 0.55 else "#0f172a"
            label_val = f"{val:.2f}" if val is not None else "n/a"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="{fill}" stroke="#e2e8f0"/>'
            )
            parts.append(
                f'<text x="{x + cell_size / 2:.1f}" y="{y + cell_size / 2 + 4:.1f}" '
                f'text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" '
                f'font-weight="600" fill="{text_color}">{label_val}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)
