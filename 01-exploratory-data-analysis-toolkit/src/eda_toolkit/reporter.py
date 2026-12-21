"""JSON, Markdown, and self-contained HTML report exporters."""

from __future__ import annotations

from dataclasses import asdict
import html
import json
from pathlib import Path
from typing import Any

from .models import (
    CleaningReport,
    DatasetComparisonReport,
    DatasetProfile,
    DatasetTable,
    GroupedAggregationReport,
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
    grouped_reports: list[GroupedAggregationReport] | None = None,
) -> dict[str, Any]:
    """Convert EDA profile and optional cleaning/quality/grouped reports into JSON-ready dict."""
    payload: dict[str, Any] = {"profile": asdict(profile)}
    for col in payload["profile"]["columns"]:
        col["dtype"] = col["dtype"].value if hasattr(col["dtype"], "value") else str(col["dtype"])
    if cleaning_report is not None:
        payload["cleaning"] = asdict(cleaning_report)
    if quality_report is not None:
        payload["quality"] = asdict(quality_report)
    if grouped_reports:
        payload["grouped_aggregations"] = [asdict(g) for g in grouped_reports]
    return payload


def write_json_report(
    output_path: Path | str,
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
    grouped_reports: list[GroupedAggregationReport] | None = None,
) -> Path:
    """Serialize profile and reports to formatted JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = profile_to_dict(
        profile,
        cleaning_report=cleaning_report,
        quality_report=quality_report,
        grouped_reports=grouped_reports,
    )
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def _render_grouped_markdown(grouped_reports: list[GroupedAggregationReport]) -> list[str]:
    """Render Markdown tables for grouped categorical aggregations."""
    lines: list[str] = []
    for report in grouped_reports:
        lines.extend(
            [
                "",
                f"## Grouped Aggregation — `{report.group_by}`",
                "",
                f"- **Matched Rows**: {report.matched_rows}/{report.total_rows} "
                f"(missing group keys: {report.missing_group_rows})",
                "",
            ]
        )
        headers = ["Group", "Rows", "Share (%)"] + [
            f"{col} (mean / sum)" for col in report.numeric_columns
        ]
        aligns = [":---", "---:", "---:"] + ["---:" for _ in report.numeric_columns]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(aligns) + " |")
        for bucket in report.groups:
            metric_cells = []
            for col in report.numeric_columns:
                m = bucket.metrics[col]
                metric_cells.append(
                    f"{m.mean} / {m.total}" if m.mean is not None else "n/a"
                )
            row_cells = [
                f"`{bucket.group_value}`",
                str(bucket.row_count),
                f"{bucket.share_pct:.2f}%",
                *metric_cells,
            ]
            lines.append("| " + " | ".join(row_cells) + " |")
    return lines


def render_markdown_report(
    profile: DatasetProfile,
    *,
    cleaning_report: CleaningReport | None = None,
    quality_report: QualityReport | None = None,
    grouped_reports: list[GroupedAggregationReport] | None = None,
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

    if grouped_reports:
        lines.extend(_render_grouped_markdown(grouped_reports))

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
    grouped_reports: list[GroupedAggregationReport] | None = None,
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

    if grouped_reports:
        for grp in grouped_reports:
            grp_svg = render_bar_chart_svg(
                f"Group Distribution: {grp.group_by}",
                [(b.group_value, b.row_count) for b in grp.groups],
            )
            chart_blocks.append(f'<div class="card">{grp_svg}</div>')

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

    grouped_html = ""
    if grouped_reports:
        g_sections: list[str] = []
        for grp in grouped_reports:
            metric_ths = "".join(
                f"<th>{html.escape(col)} (mean / sum)</th>" for col in grp.numeric_columns
            )
            g_rows: list[str] = []
            for bucket in grp.groups:
                m_tds = "".join(
                    "<td>"
                    + (
                        f"{bucket.metrics[col].mean} / {bucket.metrics[col].total}"
                        if bucket.metrics[col].mean is not None
                        else "n/a"
                    )
                    + "</td>"
                    for col in grp.numeric_columns
                )
                g_rows.append(
                    "<tr>"
                    f"<td><code>{html.escape(bucket.group_value)}</code></td>"
                    f"<td>{bucket.row_count}</td>"
                    f"<td>{bucket.share_pct:.2f}%</td>"
                    f"{m_tds}</tr>"
                )
            g_sections.append(
                "<section class=\"panel\">"
                f"<h2>Grouped Aggregation &mdash; <code>{html.escape(grp.group_by)}</code></h2>"
                f"<p>Matched rows: <strong>{grp.matched_rows}/{grp.total_rows}</strong> | "
                f"Missing group keys: <strong>{grp.missing_group_rows}</strong></p>"
                f"<table><thead><tr><th>Group</th><th>Rows</th><th>Share</th>{metric_ths}</tr></thead>"
                f"<tbody>{''.join(g_rows)}</tbody></table></section>"
            )
        grouped_html = "".join(g_sections)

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
    {grouped_html}
    {quality_html}
    <section class="panel">
      <h2>Visualizations</h2>
      <div class="charts">{''.join(chart_blocks)}</div>
    </section>
  </div>
</body>
</html>
"""


def comparison_to_dict(report: DatasetComparisonReport) -> dict[str, Any]:
    """Convert a DatasetComparisonReport into a JSON-serializable dictionary."""
    return {"comparison": asdict(report)}


def write_comparison_json(output_path: Path | str, report: DatasetComparisonReport) -> Path:
    """Serialize a DatasetComparisonReport to formatted JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(comparison_to_dict(report), indent=2), encoding="utf-8")
    return target


def render_comparison_markdown(report: DatasetComparisonReport) -> str:
    """Render a Markdown summary comparing baseline and candidate datasets."""
    row_pct = f"{report.row_pct_change:+.2f}%" if report.row_pct_change is not None else "n/a"
    lines: list[str] = [
        f"# Dataset Comparison Report — `{report.baseline_name}` vs `{report.candidate_name}`",
        "",
        "## Overview Deltas",
        "",
        f"- **Rows**: {report.baseline_rows} -> {report.candidate_rows} ({report.row_delta:+d}, {row_pct})",
        f"- **Columns**: {report.baseline_columns} -> {report.candidate_columns}",
        f"- **Completeness**: {report.baseline_completeness_pct:.2f}% -> "
        f"{report.candidate_completeness_pct:.2f}% ({report.completeness_delta_pct:+.2f}%)",
        f"- **Duplicate Rows**: {report.baseline_duplicates} -> {report.candidate_duplicates}",
        "",
        "## Schema Changes",
        "",
    ]

    if not report.schema_changes:
        lines.append("No schema differences detected.")
    else:
        lines.extend(
            [
                "| Column | Change | Baseline Type | Candidate Type |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for ch in report.schema_changes:
            lines.append(
                f"| `{ch.column}` | {ch.status} | {ch.baseline_type or '-'} | {ch.candidate_type or '-'} |"
            )

    if report.numeric_comparisons:
        lines.extend(
            [
                "",
                "## Numeric Distribution Shifts",
                "",
                "| Column | Base Mean | Cand Mean | Mean Delta | Base Median | Cand Median | Missing Delta |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for nc in report.numeric_comparisons:
            delta_str = f"{nc.mean_delta:+.4f}" if nc.mean_delta is not None else "n/a"
            if nc.mean_pct_change is not None:
                delta_str += f" ({nc.mean_pct_change:+.2f}%)"
            lines.append(
                f"| `{nc.column}` | {nc.baseline_mean} | {nc.candidate_mean} | {delta_str} | "
                f"{nc.baseline_median} | {nc.candidate_median} | {nc.missing_pct_delta:+.2f}% |"
            )

    if report.categorical_comparisons:
        lines.extend(
            [
                "",
                "## Categorical Distribution Shifts",
                "",
                "| Column | Base Unique | Cand Unique | Mode Shift | New Values | Dropped Values |",
                "| :--- | ---: | ---: | :--- | :--- | :--- |",
            ]
        )
        for cc in report.categorical_comparisons:
            mode_shift = (
                f"{cc.baseline_mode} -> {cc.candidate_mode}"
                if cc.mode_changed
                else f"{cc.candidate_mode} (unchanged)"
            )
            new_vals = ", ".join(cc.new_categories) if cc.new_categories else "-"
            drop_vals = ", ".join(cc.dropped_categories) if cc.dropped_categories else "-"
            lines.append(
                f"| `{cc.column}` | {cc.baseline_unique} | {cc.candidate_unique} | "
                f"{mode_shift} | {new_vals} | {drop_vals} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_comparison_html(report: DatasetComparisonReport) -> str:
    """Render a self-contained HTML5 comparison dashboard."""
    base_name = html.escape(report.baseline_name)
    cand_name = html.escape(report.candidate_name)
    row_pct = f" ({report.row_pct_change:+.2f}%)" if report.row_pct_change is not None else ""

    schema_rows = "".join(
        f"<tr><td><code>{html.escape(ch.column)}</code></td><td>{html.escape(ch.status)}</td>"
        f"<td>{html.escape(ch.baseline_type or '-')}</td><td>{html.escape(ch.candidate_type or '-')}</td></tr>"
        for ch in report.schema_changes
    ) or '<tr><td colspan="4">No schema changes detected.</td></tr>'

    num_rows = "".join(
        f"<tr><td><code>{html.escape(nc.column)}</code></td>"
        f"<td>{nc.baseline_mean}</td><td>{nc.candidate_mean}</td>"
        f"<td>{nc.mean_delta}</td><td>{nc.baseline_median}</td><td>{nc.candidate_median}</td>"
        f"<td>{nc.missing_pct_delta:+.2f}%</td></tr>"
        for nc in report.numeric_comparisons
    ) or '<tr><td colspan="7">No shared numeric columns.</td></tr>'

    cat_rows = "".join(
        f"<tr><td><code>{html.escape(cc.column)}</code></td>"
        f"<td>{cc.baseline_unique} &rarr; {cc.candidate_unique}</td>"
        f"<td>{html.escape(str(cc.baseline_mode))} &rarr; {html.escape(str(cc.candidate_mode))}</td>"
        f"<td>{html.escape(', '.join(cc.new_categories) or '-')}</td>"
        f"<td>{html.escape(', '.join(cc.dropped_categories) or '-')}</td></tr>"
        for cc in report.categorical_comparisons
    ) or '<tr><td colspan="5">No shared categorical columns.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dataset Comparison — {base_name} vs {cand_name}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 24px; background: #f1f5f9; color: #0f172a; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
    .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .kpi .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 20px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f8fafc; color: #334155; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Dataset Comparison &mdash; {base_name} vs {cand_name}</h1>
    <div class="kpis">
      <div class="kpi"><div class="label">Rows</div><div class="value">{report.baseline_rows} &rarr; {report.candidate_rows} ({report.row_delta:+d}{row_pct})</div></div>
      <div class="kpi"><div class="label">Columns</div><div class="value">{report.baseline_columns} &rarr; {report.candidate_columns}</div></div>
      <div class="kpi"><div class="label">Completeness</div><div class="value">{report.baseline_completeness_pct:.2f}% &rarr; {report.candidate_completeness_pct:.2f}% ({report.completeness_delta_pct:+.2f}%)</div></div>
      <div class="kpi"><div class="label">Duplicates</div><div class="value">{report.baseline_duplicates} &rarr; {report.candidate_duplicates}</div></div>
    </div>
    <section class="panel"><h2>Schema Changes</h2><table><thead><tr><th>Column</th><th>Status</th><th>Baseline</th><th>Candidate</th></tr></thead><tbody>{schema_rows}</tbody></table></section>
    <section class="panel"><h2>Numeric Distribution Shifts</h2><table><thead><tr><th>Column</th><th>Base Mean</th><th>Cand Mean</th><th>Delta</th><th>Base Median</th><th>Cand Median</th><th>Missing Delta</th></tr></thead><tbody>{num_rows}</tbody></table></section>
    <section class="panel"><h2>Categorical Distribution Shifts</h2><table><thead><tr><th>Column</th><th>Unique</th><th>Mode</th><th>New Values</th><th>Dropped Values</th></tr></thead><tbody>{cat_rows}</tbody></table></section>
  </div>
</body>
</html>
"""
