"""Exploratory Data Analysis toolkit package."""

from .cleaner import clean_table, write_csv
from .comparator import compare_datasets
from .loader import load_csv
from .models import (
    CategoricalComparison,
    CleaningAction,
    CleaningConfig,
    CleaningReport,
    ColumnProfile,
    ColumnType,
    DatasetComparisonReport,
    DatasetProfile,
    DatasetTable,
    GroupBucket,
    GroupedAggregationReport,
    GroupNumericMetrics,
    NumericComparison,
    QualityCheckResult,
    QualityReport,
    QualityRule,
    SchemaChange,
    ValidationError,
)
from .profiler import aggregate_by_group, profile_dataset
from .quality import load_rules_from_json, validate_table
from .reporter import (
    comparison_to_dict,
    profile_to_dict,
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

__version__ = "1.0.0"

__all__ = [
    "CategoricalComparison",
    "CleaningAction",
    "CleaningConfig",
    "CleaningReport",
    "ColumnProfile",
    "ColumnType",
    "DatasetComparisonReport",
    "DatasetProfile",
    "DatasetTable",
    "GroupBucket",
    "GroupedAggregationReport",
    "GroupNumericMetrics",
    "NumericComparison",
    "QualityCheckResult",
    "QualityReport",
    "QualityRule",
    "SchemaChange",
    "ValidationError",
    "aggregate_by_group",
    "clean_table",
    "compare_datasets",
    "comparison_to_dict",
    "load_csv",
    "load_rules_from_json",
    "profile_dataset",
    "profile_to_dict",
    "render_bar_chart_svg",
    "render_comparison_html",
    "render_comparison_markdown",
    "render_correlation_heatmap_svg",
    "render_histogram_svg",
    "render_html_report",
    "render_markdown_report",
    "validate_table",
    "write_comparison_json",
    "write_csv",
    "write_json_report",
]
