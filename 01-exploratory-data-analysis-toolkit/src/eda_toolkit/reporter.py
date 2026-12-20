"""JSON, Markdown, and self-contained HTML report exporters."""

from __future__ import annotations

from dataclasses import asdict
import html
import json
from pathlib import Path
from typing import Any

from .models import (
    CleaningReport,
    DatasetProfile,
    DatasetTable,
    QualityReport,
)
from .visualizer import (
    render_bar_chart_svg,
    render_correlation_heatmap_svg,
    render_histogram_svg,
)


def profile_to_dict(
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
) -> dict[str, Any]:
    """Convert EDA profile and optional cleaning/quality reports into JSON-ready dict."""
    payload: dict[str, Any] = {"profile": asdict(profile)}
    for col in payload["profile"]["columns"]:
        col["dtype"] = col["dtype"].value if hasattr(col["dtype"], "value") else str(col["dtype"])
    if cleaning_report is not None:
        payload["cleaning"] = asdict(cleaning_report)
    if quality_report is not None:
        payload["quality"] = asdict(quality_report)
    return payload


def write_json_report(
    output_path: Path | str,
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
) -> Path:
    """Serialize profile and reports to formatted JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = profile_to_dict(
        profile,
        cleaning_report=cleaning_report,
        quality_report=quality_report,
    )
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def render_markdown_report(
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
) -> str:
    """Render a structured Markdown summary of dataset profiling and checks."""
    lines: list[str] = [
        f"# Exploratory Data Analysis Report — `{profile.source_name or 'dataset'}`",
        "",
        "## Dataset Overview",
        "",
        f"- **Rows**: {profile.row_count}",
        f"- **Columns**: {profile.column_count}",
        f"- **Duplicate Rows**: {profile.duplicate_row_count}",
        f"- **Missing Cells**: {profile.total_missing_cells}",
        f"- **Completeness**: {profile.completeness_pct:.2f}%",
        "",
    ]

    if cleaning_report is not None:
        lines.extend(
            [
                "## Cleaning Summary",
                "",
                f"- **Input Rows**: {cleaning_report.input_rows}",
                f"- **Output Rows**: {cleaning_report.output_rows}",
                f"- **Duplicates Removed**: {cleaning_report.duplicates_removed}",
                f"- **Rows Dropped (Sparse)**: {cleaning_report.rows_dropped_missing}",
                f"- **Cells Trimmed**: {cleaning_report.cells_trimmed}",
                f"- **Cells Coerced to Null**: {cleaning_report.cells_coerced_to_null}",
                f"- **Cells Imputed**: {cleaning_report.cells_imputed}",
                "",
            ]
        )

    lines.extend(
        [
            "## Column Profiles",
            "",
            "| Column | Type | Non-Null | Missing (%) | Unique | Key Summary |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for col in profile.columns:
        if col.numeric is not None:
            s = col.numeric
            summary = (
                f"mean={s.mean}, median={s.median}, std={s.std_dev}, "
                f"range=[{s.min_val}, {s.max_val}], outliers={s.outlier_count}"
            )
            lines.append(
                f"| `{col.name}` | {col.dtype.value} | {s.count} | {s.missing_pct:.2f}% | "
                f"{s.unique} | {summary} |"
            )
        elif col.categorical is not None:
            c = col.categorical
            mode_info = f"mode='{c.mode}' ({c.mode_count})" if c.mode is not None else "empty"
            if c.min_date and c.max_date:
                mode_info += f", range=[{c.min_date}, {c.max_date}]"
            lines.append(
                f"| `{col.name}` | {col.dtype.value} | {c.count} | {c.missing_pct:.2f}% | "
                f"{c.unique} | {mode_info} |"
            )

    if quality_report is not None:
        status_label = "PASSED" if quality_report.passed else "FAILED"
        lines.extend(
            [
                "",
                f"## Data-Quality Assertions ({status_label}: {quality_report.passed_checks}/{quality_report.total_checks})",
                "",
                "| Status | Rule | Column | Details |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for res in quality_report.results:
            badge = "PASS" if res.passed else "FAIL"
            col_label = f"`{res.column}`" if res.column else "_dataset_"
            lines.append(f"| {badge} | `{res.rule_type}` | {col_label} | {res.message} |")

    lines.append("")
    return "\n".join(lines)


def render_html_report(
    table: DatasetTable,
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
) -> str:
    """Render a self-contained HTML5 EDA dashboard with embedded SVG charts."""
    title = html.escape(profile.source_name or "Dataset")

    chart_blocks: list[str] = []
    for col_prof in profile.columns:
        if col_prof.numeric is not None:
            nums = [
                float(v)
                for v in table.column_values(col_prof.name)
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            svg = render_histogram_svg(f"Distribution: {col_prof.name}", nums)
            chart_blocks.append(f'<div class="card">{svg}</div>')
        elif col_prof.categorical is not None and col_prof.dtype.value in ("categorical", "boolean"):
            svg = render_bar_chart_svg(
                f"Top Values: {col_prof.name}",
                col_prof.categorical.top_values,
            )
            chart_blocks.append(f'<div class="card">{svg}</div>')

    if len(profile.correlation_columns) >= 2:
        heatmap_svg = render_correlation_heatmap_svg(
            profile.correlation_columns,
            profile.correlation_matrix,
        )
        chart_blocks.append(f'<div class="card wide">{heatmap_svg}</div>')

    col_rows_html: list[str] = []
    for col_prof in profile.columns:
        if col_prof.numeric is not None:
            s = col_prof.numeric
            detail = (
                f"mean={s.mean}, median={s.median}, std={s.std_dev}, "
                f"IQR={s.iqr}, outliers={s.outlier_count}"
            )
            non_null, miss_pct, unique = s.count, s.missing_pct, s.unique
        else:
            c = col_prof.categorical
            assert c is not None
            detail = f"mode={html.escape(str(c.mode))} ({c.mode_count})"
            non_null, miss_pct, unique = c.count, c.missing_pct, c.unique
        col_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(col_prof.name)}</code></td>"
            f"<td>{html.escape(col_prof.dtype.value)}</td>"
            f"<td>{non_null}</td>"
            f"<td>{miss_pct:.2f}%</td>"
            f"<td>{unique}</td>"
            f"<td>{detail}</td>"
            "</tr>"
        )

    cleaning_html = ""
    if cleaning_report is not None:
        action_items = "".join(
            f"<li>{html.escape(a.detail)}</li>" for a in cleaning_report.actions
        ) or "<li>No cleaning modifications needed.</li>"
        cleaning_html = (
            "<section class=\"panel\"><h2>Cleaning Audit Log</h2>"
            f"<p>Input rows: <strong>{cleaning_report.input_rows}</strong> &rarr; "
            f"Output rows: <strong>{cleaning_report.output_rows}</strong> | "
            f"Duplicates removed: <strong>{cleaning_report.duplicates_removed}</strong> | "
            f"Imputed cells: <strong>{cleaning_report.cells_imputed}</strong></p>"
            f"<ul>{action_items}</ul></section>"
        )

    quality_html = ""
    if quality_report is not None:
        q_rows = []
        for res in quality_report.results:
            cls = "pass" if res.passed else "fail"
            badge = "PASS" if res.passed else "FAIL"
            col_name = html.escape(res.column) if res.column else "dataset"
            q_rows.append(
                f"<tr><td><span class=\"badge {cls}\">{badge}</span></td>"
                f"<td><code>{html.escape(res.rule_type)}</code></td>"
                f"<td>{col_name}</td>"
                f"<td>{html.escape(res.message)}</td></tr>"
            )
        quality_html = (
            "<section class=\"panel\"><h2>Data-Quality Assertions</h2>"
            f"<p>Passed <strong>{quality_report.passed_checks}/{quality_report.total_checks}</strong> checks.</p>"
            "<table><thead><tr><th>Status</th><th>Rule</th><th>Column</th><th>Message</th></tr></thead>"
            f"<tbody>{''.join(q_rows)}</tbody></table></section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EDA Report — {title}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 24px; background: #f1f5f9; color: #0f172a; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ margin-top: 0; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
    .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 20px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f8fafc; color: #334155; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
    .card svg {{ width: 100%; height: auto; display: block; }}
    .card.wide {{ grid-column: 1 / -1; }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge.pass {{ background: #dcfce7; color: #166534; }}
    .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Exploratory Data Analysis — {title}</h1>
    <div class="kpis">
      <div class="kpi"><div class="label">Rows</div><div class="value">{profile.row_count}</div></div>
      <div class="kpi"><div class="label">Columns</div><div class="value">{profile.column_count}</div></div>
      <div class="kpi"><div class="label">Duplicate Rows</div><div class="value">{profile.duplicate_row_count}</div></div>
      <div class="kpi"><div class="label">Completeness</div><div class="value">{profile.completeness_pct:.2f}%</div></div>
    </div>
    {cleaning_html}
    <section class="panel">
      <h2>Statistical Column Profiles</h2>
      <table>
        <thead><tr><th>Column</th><th>Type</th><th>Non-Null</th><th>Missing</th><th>Unique</th><th>Summary</th></tr></thead>
        <tbody>{''.join(col_rows_html)}</tbody>
      </table>
    </section>
    {quality_html}
    <section class="panel">
      <h2>Visualizations</h2>
      <div class="charts">{''.join(chart_blocks)}</div>
    </section>
  </div>
</body>
</html>
"""
