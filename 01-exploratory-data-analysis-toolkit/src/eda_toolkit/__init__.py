"""Exploratory Data Analysis toolkit package."""

from .cleaner import clean_table, write_csv
from .loader import load_csv
from .models import (
    CleaningAction,
    CleaningConfig,
    CleaningReport,
    ColumnProfile,
    ColumnType,
    DatasetProfile,
    DatasetTable,
    QualityCheckResult,
    QualityReport,
    QualityRule,
    ValidationError,
)
from .profiler import profile_dataset
from .quality import load_rules_from_json, validate_table
from .reporter import (
    profile_to_dict,
    render_html_report,
    render_markdown_report,
    write_json_report,
)
from .visualizer import (
    render_bar_chart_svg,
    render_correlation_heatmap_svg,
    render_histogram_svg,
)

__version__ = "0.1.0"

__all__ = [
    "CleaningAction",
    "CleaningConfig",
    "CleaningReport",
    "ColumnProfile",
    "ColumnType",
    "DatasetProfile",
    "DatasetTable",
    "QualityCheckResult",
    "QualityReport",
    "QualityRule",
    "ValidationError",
    "clean_table",
    "load_csv",
    "load_rules_from_json",
    "profile_dataset",
    "profile_to_dict",
    "render_bar_chart_svg",
    "render_correlation_heatmap_svg",
    "render_histogram_svg",
    "render_html_report",
    "render_markdown_report",
    "validate_table",
    "write_csv",
    "write_json_report",
]
