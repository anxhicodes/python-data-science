"""Command-line interface for reproducible EDA, cleaning, quality checks, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Sequence

from .cleaner import clean_table, write_csv
from .comparator import compare_datasets
from .loader import load_csv
from .models import (
    CleaningConfig,
    DatasetComparisonReport,
    DatasetProfile,
    GroupedAggregationReport,
    QualityReport,
    ValidationError,
)
from .profiler import aggregate_by_group, profile_dataset
from .quality import load_rules_from_json, validate_table
from .reporter import (
    render_comparison_html,
    render_comparison_markdown,
    render_html_report,
    render_markdown_report,
    write_comparison_json,
    write_json_report,
)
from .visualizer import (
    render_bar_chart_svg,
    render_correlation_heatmap_svg,
    render_histogram_svg,
)


def _safe_filename(name: str) -> str:
    """Convert an arbitrary column name into a safe filename slug."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "column"


def _print_profile_summary(profile: DatasetProfile) -> None:
    """Print a concise statistical summary table to stdout."""
    print(f"Dataset: {profile.source_name or 'input'}")
    print(
        f"Rows: {profile.row_count} | Columns: {profile.column_count} | "
        f"Duplicates: {profile.duplicate_row_count} | "
        f"Completeness: {profile.completeness_pct:.2f}%"
    )
    print("-" * 78)
    for col in profile.columns:
        if col.numeric is not None:
            s = col.numeric
            print(
                f"{col.name:<20} [{col.dtype.value:<11}] "
                f"n={s.count} miss={s.missing} mean={s.mean} med={s.median} "
                f"std={s.std_dev} outliers={s.outlier_count}"
            )
        elif col.categorical is not None:
            c = col.categorical
            print(
                f"{col.name:<20} [{col.dtype.value:<11}] "
                f"n={c.count} miss={c.missing} unique={c.unique} mode={c.mode} ({c.mode_count})"
            )


def _print_quality_report(report: QualityReport) -> None:
    """Print data-quality assertion results to stdout."""
    status = "PASSED" if report.passed else "FAILED"
    print(f"Quality Validation: {status} ({report.passed_checks}/{report.total_checks} checks)")
    for res in report.results:
        badge = "PASS" if res.passed else "FAIL"
        col_label = res.column or "dataset"
        print(f"  [{badge}] {res.rule_type} ({col_label}): {res.message}")
        if res.sample_failures:
            print(f"         Samples: {', '.join(res.sample_failures)}")


def _print_grouped_report(report: GroupedAggregationReport) -> None:
    """Print grouped categorical aggregation metrics to stdout."""
    print(
        f"Grouped by '{report.group_by}' "
        f"(matched={report.matched_rows}/{report.total_rows}, missing_keys={report.missing_group_rows}):"
    )
    for bucket in report.groups:
        parts = [f"{bucket.group_value} (n={bucket.row_count}, {bucket.share_pct:.1f}%)"]
        for col in report.numeric_columns:
            m = bucket.metrics[col]
            parts.append(f"{col}: mean={m.mean}, sum={m.total}")
        print("  " + " | ".join(parts))


def _print_comparison_report(report: DatasetComparisonReport) -> None:
    """Print multi-dataset comparison summary to stdout."""
    print(f"Comparison: {report.baseline_name} -> {report.candidate_name}")
    print(
        f"Rows: {report.baseline_rows} -> {report.candidate_rows} ({report.row_delta:+d}) | "
        f"Completeness: {report.baseline_completeness_pct:.2f}% -> "
        f"{report.candidate_completeness_pct:.2f}% ({report.completeness_delta_pct:+.2f}%)"
    )
    if report.schema_changes:
        changes = ", ".join(f"{c.column}:{c.status}" for c in report.schema_changes)
        print(f"Schema changes: {changes}")
    else:
        print("Schema changes: none")
    for nc in report.numeric_comparisons:
        print(
            f"  [num] {nc.column}: mean {nc.baseline_mean} -> {nc.candidate_mean} "
            f"(delta={nc.mean_delta})"
        )
    for cc in report.categorical_comparisons:
        print(
            f"  [cat] {cc.column}: unique {cc.baseline_unique} -> {cc.candidate_unique}, "
            f"mode {cc.baseline_mode} -> {cc.candidate_mode}"
        )


def _parse_metrics_arg(raw_metrics: str | None) -> list[str] | None:
    """Split comma-separated numeric column names into a list."""
    if not raw_metrics:
        return None
    cols = [part.strip() for part in raw_metrics.split(",") if part.strip()]
    return cols or None


def _build_cleaning_config(args: argparse.Namespace) -> CleaningConfig:
    """Construct CleaningConfig from parsed CLI flags."""
    return CleaningConfig(
        trim_whitespace=not getattr(args, "no_trim", False),
        drop_duplicates=not getattr(args, "keep_duplicates", False),
        coerce_invalid_types=not getattr(args, "no_coerce", False),
        impute_numeric=getattr(args, "impute_numeric", None),
        impute_categorical=getattr(args, "impute_categorical", None),
        drop_missing_threshold=getattr(args, "drop_missing_threshold", None),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="eda-toolkit",
        description="Reproducible exploratory data analysis, cleaning, quality checks, and reporting.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # profile
    p_prof = subparsers.add_parser("profile", help="Compute statistical profile for a CSV dataset.")
    p_prof.add_argument("--input", required=True, help="Path to input CSV file.")
    p_prof.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_prof.add_argument("--group-by", action="append", default=[], help="Categorical column(s) to aggregate by.")
    p_prof.add_argument("--metrics", help="Comma-separated numeric columns for grouped aggregation.")
    p_prof.add_argument("--json-out", help="Optional path to write JSON profile.")
    p_prof.add_argument("--md-out", help="Optional path to write Markdown summary.")

    # groupby
    p_grp = subparsers.add_parser("groupby", help="Compute grouped numeric aggregations by a column.")
    p_grp.add_argument("--input", required=True, help="Path to input CSV file.")
    p_grp.add_argument("--by", required=True, help="Column name to group rows by.")
    p_grp.add_argument("--metrics", help="Comma-separated numeric columns to aggregate.")
    p_grp.add_argument("--include-missing", action="store_true", help="Include rows with missing group keys.")
    p_grp.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_grp.add_argument("--json-out", help="Optional path to write JSON output.")
    p_grp.add_argument("--md-out", help="Optional path to write Markdown output.")

    # compare
    p_cmp = subparsers.add_parser("compare", help="Compare baseline and candidate CSV datasets.")
    p_cmp.add_argument("--baseline", required=True, help="Path to baseline CSV dataset.")
    p_cmp.add_argument("--candidate", required=True, help="Path to candidate CSV dataset.")
    p_cmp.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_cmp.add_argument("--json-out", help="Optional path to write JSON comparison report.")
    p_cmp.add_argument("--md-out", help="Optional path to write Markdown comparison report.")
    p_cmp.add_argument("--html-out", help="Optional path to write HTML comparison report.")

    # clean
    p_clean = subparsers.add_parser("clean", help="Clean a CSV dataset and write output CSV.")
    p_clean.add_argument("--input", required=True, help="Path to input CSV file.")
    p_clean.add_argument("--output", required=True, help="Path to cleaned output CSV file.")
    p_clean.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_clean.add_argument("--no-trim", action="store_true", help="Disable whitespace trimming.")
    p_clean.add_argument("--keep-duplicates", action="store_true", help="Keep duplicate rows.")
    p_clean.add_argument("--no-coerce", action="store_true", help="Do not coerce invalid typed cells to null.")
    p_clean.add_argument(
        "--impute-numeric",
        choices=["mean", "median", "zero"],
        help="Strategy to impute missing numeric values.",
    )
    p_clean.add_argument(
        "--impute-categorical",
        choices=["mode", "unknown"],
        help="Strategy to impute missing categorical/text values.",
    )
    p_clean.add_argument(
        "--drop-missing-threshold",
        type=float,
        help="Drop rows whose missing ratio exceeds this threshold (0.0 < t <= 1.0).",
    )

    # validate
    p_val = subparsers.add_parser("validate", help="Run JSON data-quality assertions against a CSV.")
    p_val.add_argument("--input", required=True, help="Path to input CSV file.")
    p_val.add_argument("--rules", required=True, help="Path to JSON quality contract.")
    p_val.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_val.add_argument("--json-out", help="Optional path to write JSON validation results.")

    # report
    p_rep = subparsers.add_parser(
        "report",
        help="Run end-to-end EDA pipeline (optional cleaning, profiling, quality checks, HTML/SVG/MD/JSON).",
    )
    p_rep.add_argument("--input", required=True, help="Path to input CSV file.")
    p_rep.add_argument("--output-dir", required=True, help="Directory to write generated report artifacts.")
    p_rep.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    p_rep.add_argument("--rules", help="Optional JSON data-quality contract path.")
    p_rep.add_argument("--group-by", action="append", default=[], help="Categorical column(s) to aggregate by.")
    p_rep.add_argument("--metrics", help="Comma-separated numeric columns for grouped aggregation.")
    p_rep.add_argument("--clean", action="store_true", help="Apply deterministic cleaning before profiling.")
    p_rep.add_argument("--no-trim", action="store_true", help="Disable whitespace trimming when --clean is set.")
    p_rep.add_argument("--keep-duplicates", action="store_true", help="Keep duplicate rows when --clean is set.")
    p_rep.add_argument("--no-coerce", action="store_true", help="Disable invalid type coercion when --clean is set.")
    p_rep.add_argument("--impute-numeric", choices=["mean", "median", "zero"])
    p_rep.add_argument("--impute-categorical", choices=["mode", "unknown"])
    p_rep.add_argument("--drop-missing-threshold", type=float)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point returning an integer process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "compare":
            baseline_table = load_csv(args.baseline, delimiter=args.delimiter)
            candidate_table = load_csv(args.candidate, delimiter=args.delimiter)
            cmp_report = compare_datasets(baseline_table, candidate_table)
            _print_comparison_report(cmp_report)
            if args.json_out:
                write_comparison_json(args.json_out, cmp_report)
                print(f"Wrote JSON comparison to {args.json_out}")
            if args.md_out:
                md_path = Path(args.md_out)
                md_path.parent.mkdir(parents=True, exist_ok=True)
                md_path.write_text(render_comparison_markdown(cmp_report), encoding="utf-8")
                print(f"Wrote Markdown comparison to {md_path}")
            if args.html_out:
                html_path = Path(args.html_out)
                html_path.parent.mkdir(parents=True, exist_ok=True)
                html_path.write_text(render_comparison_html(cmp_report), encoding="utf-8")
                print(f"Wrote HTML comparison to {html_path}")
            return 0

        table = load_csv(args.input, delimiter=args.delimiter)

        if args.command == "profile":
            profile = profile_dataset(table)
            metric_cols = _parse_metrics_arg(args.metrics)
            grouped_reports = [
                aggregate_by_group(table, col, numeric_columns=metric_cols)
                for col in args.group_by
            ]
            _print_profile_summary(profile)
            for grp in grouped_reports:
                print()
                _print_grouped_report(grp)
            if args.json_out:
                write_json_report(
                    args.json_out,
                    profile,
                    grouped_reports=grouped_reports or None,
                )
                print(f"Wrote JSON profile to {args.json_out}")
            if args.md_out:
                md_path = Path(args.md_out)
                md_path.parent.mkdir(parents=True, exist_ok=True)
                md_path.write_text(
                    render_markdown_report(
                        profile,
                        grouped_reports=grouped_reports or None,
                    ),
                    encoding="utf-8",
                )
                print(f"Wrote Markdown report to {md_path}")
            return 0

        if args.command == "groupby":
            profile = profile_dataset(table)
            metric_cols = _parse_metrics_arg(args.metrics)
            grp = aggregate_by_group(
                table,
                args.by,
                numeric_columns=metric_cols,
                include_missing=args.include_missing,
            )
            _print_grouped_report(grp)
            if args.json_out:
                write_json_report(args.json_out, profile, grouped_reports=[grp])
                print(f"Wrote JSON grouped report to {args.json_out}")
            if args.md_out:
                md_path = Path(args.md_out)
                md_path.parent.mkdir(parents=True, exist_ok=True)
                md_path.write_text(
                    render_markdown_report(profile, grouped_reports=[grp]),
                    encoding="utf-8",
                )
                print(f"Wrote Markdown grouped report to {md_path}")
            return 0

        if args.command == "clean":
            cfg = _build_cleaning_config(args)
            cleaned_table, cleaning_report = clean_table(table, cfg)
            out_path = write_csv(cleaned_table, args.output)
            print(
                f"Cleaned '{table.source_name}': {cleaning_report.input_rows} -> "
                f"{cleaning_report.output_rows} rows (duplicates removed: "
                f"{cleaning_report.duplicates_removed}, imputed: {cleaning_report.cells_imputed})."
            )
            print(f"Wrote cleaned CSV to {out_path}")
            return 0

        if args.command == "validate":
            rules = load_rules_from_json(args.rules)
            q_report = validate_table(table, rules)
            _print_quality_report(q_report)
            if args.json_out:
                profile = profile_dataset(table)
                write_json_report(args.json_out, profile, quality_report=q_report)
            return 0 if q_report.passed else 1

        if args.command == "report":
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            cleaning_report = None
            working_table = table
            if args.clean:
                cfg = _build_cleaning_config(args)
                working_table, cleaning_report = clean_table(table, cfg)
                write_csv(working_table, out_dir / "cleaned_data.csv")

            profile = profile_dataset(working_table)
            metric_cols = _parse_metrics_arg(args.metrics)
            grouped_reports = [
                aggregate_by_group(working_table, col, numeric_columns=metric_cols)
                for col in args.group_by
            ]
            quality_report = None
            if args.rules:
                rules = load_rules_from_json(args.rules)
                quality_report = validate_table(working_table, rules)

            write_json_report(
                out_dir / "profile.json",
                profile,
                cleaning_report=cleaning_report,
                quality_report=quality_report,
                grouped_reports=grouped_reports or None,
            )
            (out_dir / "summary.md").write_text(
                render_markdown_report(
                    profile,
                    cleaning_report=cleaning_report,
                    quality_report=quality_report,
                    grouped_reports=grouped_reports or None,
                ),
                encoding="utf-8",
            )
            (out_dir / "eda_report.html").write_text(
                render_html_report(
                    working_table,
                    profile,
                    cleaning_report=cleaning_report,
                    quality_report=quality_report,
                    grouped_reports=grouped_reports or None,
                ),
                encoding="utf-8",
            )

            charts_dir = out_dir / "charts"
            charts_dir.mkdir(parents=True, exist_ok=True)
            for col_prof in profile.columns:
                slug = _safe_filename(col_prof.name)
                if col_prof.numeric is not None:
                    nums = [
                        float(v)
                        for v in working_table.column_values(col_prof.name)
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    ]
                    svg = render_histogram_svg(f"Distribution: {col_prof.name}", nums)
                    (charts_dir / f"{slug}_hist.svg").write_text(svg, encoding="utf-8")
                elif col_prof.categorical is not None and col_prof.dtype.value in ("categorical", "boolean"):
                    svg = render_bar_chart_svg(
                        f"Top Values: {col_prof.name}",
                        col_prof.categorical.top_values,
                    )
                    (charts_dir / f"{slug}_bar.svg").write_text(svg, encoding="utf-8")

            if len(profile.correlation_columns) >= 2:
                heatmap = render_correlation_heatmap_svg(
                    profile.correlation_columns,
                    profile.correlation_matrix,
                )
                (charts_dir / "correlation_heatmap.svg").write_text(heatmap, encoding="utf-8")

            for grp in grouped_reports:
                grp_slug = _safe_filename(grp.group_by)
                grp_svg = render_bar_chart_svg(
                    f"Group Distribution: {grp.group_by}",
                    [(b.group_value, b.row_count) for b in grp.groups],
                )
                (charts_dir / f"group_{grp_slug}_bar.svg").write_text(grp_svg, encoding="utf-8")

            _print_profile_summary(profile)
            for grp in grouped_reports:
                print()
                _print_grouped_report(grp)
            if quality_report is not None:
                print()
                _print_quality_report(quality_report)
            print(f"\nGenerated EDA artifacts in {out_dir}")
            if quality_report is not None and not quality_report.passed:
                return 1
            return 0

    except ValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
