"""Domain models and validation exceptions for the EDA toolkit."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ValidationError(ValueError):
    """Raised when input data, configuration, or quality rules are invalid."""


class ColumnType(str, Enum):
    """Supported inferred column data types."""

    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    CATEGORICAL = "categorical"
    TEXT = "text"

    @property
    def is_numeric(self) -> bool:
        """Return True if the column type supports numeric statistics."""
        return self in (ColumnType.INTEGER, ColumnType.FLOAT)


@dataclass
class DatasetTable:
    """In-memory tabular dataset with column names and inferred types."""

    columns: list[str]
    rows: list[dict[str, Any]]
    inferred_types: dict[str, ColumnType]
    source_name: str = ""

    @property
    def row_count(self) -> int:
        """Return the number of rows in the table."""
        return len(self.rows)

    @property
    def column_count(self) -> int:
        """Return the number of columns in the table."""
        return len(self.columns)

    def column_values(self, column: str) -> list[Any]:
        """Return all values for the given column in row order."""
        if column not in self.inferred_types:
            raise ValidationError(f"Unknown column: '{column}'.")
        return [row.get(column) for row in self.rows]


@dataclass(frozen=True)
class CleaningConfig:
    """Configuration options controlling deterministic data cleaning."""

    trim_whitespace: bool = True
    drop_duplicates: bool = True
    coerce_invalid_types: bool = True
    impute_numeric: str | None = None
    impute_categorical: str | None = None
    drop_missing_threshold: float | None = None

    def validate(self) -> None:
        """Validate configuration values and raise ValidationError on invalid options."""
        valid_num = {None, "mean", "median", "zero"}
        if self.impute_numeric not in valid_num:
            raise ValidationError(
                f"Invalid impute_numeric strategy '{self.impute_numeric}'. "
                "Expected one of: mean, median, zero."
            )
        valid_cat = {None, "mode", "unknown"}
        if self.impute_categorical not in valid_cat:
            raise ValidationError(
                f"Invalid impute_categorical strategy '{self.impute_categorical}'. "
                "Expected one of: mode, unknown."
            )
        if self.drop_missing_threshold is not None and not (0.0 < self.drop_missing_threshold <= 1.0):
            raise ValidationError(
                "drop_missing_threshold must be strictly greater than 0.0 and at most 1.0."
            )


@dataclass(frozen=True)
class CleaningAction:
    """Individual audit-log entry recorded during data cleaning."""

    column: str
    action: str
    count: int
    detail: str


@dataclass(frozen=True)
class CleaningReport:
    """Summary of transformations applied while cleaning a dataset."""

    input_rows: int
    output_rows: int
    duplicates_removed: int
    rows_dropped_missing: int
    cells_trimmed: int
    cells_imputed: int
    cells_coerced_to_null: int
    actions: list[CleaningAction] = field(default_factory=list)


@dataclass(frozen=True)
class NumericStats:
    """Descriptive statistics and Tukey outlier bounds for a numeric column."""

    count: int
    missing: int
    missing_pct: float
    unique: int
    min_val: float | None
    max_val: float | None
    mean: float | None
    median: float | None
    std_dev: float | None
    variance: float | None
    q1: float | None
    q3: float | None
    iqr: float | None
    skewness: float | None
    outlier_lower_bound: float | None
    outlier_upper_bound: float | None
    outlier_count: int


@dataclass(frozen=True)
class CategoricalStats:
    """Frequency and cardinality statistics for non-numeric columns."""

    count: int
    missing: int
    missing_pct: float
    unique: int
    mode: str | None
    mode_count: int
    top_values: list[tuple[str, int]]
    min_date: str | None = None
    max_date: str | None = None


@dataclass(frozen=True)
class ColumnProfile:
    """Complete statistical profile for a single column."""

    name: str
    dtype: ColumnType
    total_rows: int
    numeric: NumericStats | None = None
    categorical: CategoricalStats | None = None


@dataclass(frozen=True)
class DatasetProfile:
    """Dataset-wide statistical profile including correlations and completeness."""

    source_name: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    total_missing_cells: int
    completeness_pct: float
    columns: list[ColumnProfile]
    correlation_columns: list[str]
    correlation_matrix: list[list[float | None]]


@dataclass(frozen=True)
class QualityRule:
    """Declarative data-quality assertion rule."""

    rule_type: str
    column: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class QualityCheckResult:
    """Evaluation outcome for a single data-quality rule."""

    rule_type: str
    column: str | None
    passed: bool
    failed_count: int
    message: str
    sample_failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class QualityReport:
    """Aggregate report for all evaluated data-quality assertions."""

    total_checks: int
    passed_checks: int
    failed_checks: int
    passed: bool
    results: list[QualityCheckResult]


@dataclass(frozen=True)
class GroupNumericMetrics:
    """Aggregated numeric metrics for a single group bucket."""

    count: int
    missing: int
    total: float | None
    mean: float | None
    median: float | None
    min_val: float | None
    max_val: float | None
    std_dev: float | None


@dataclass(frozen=True)
class GroupBucket:
    """Single categorical group with row share and per-column numeric metrics."""

    group_value: str
    row_count: int
    share_pct: float
    metrics: dict[str, GroupNumericMetrics]


@dataclass(frozen=True)
class GroupedAggregationReport:
    """Grouped numeric aggregations segmented by a categorical column."""

    group_by: str
    total_rows: int
    matched_rows: int
    missing_group_rows: int
    numeric_columns: list[str]
    groups: list[GroupBucket]


@dataclass(frozen=True)
class SchemaChange:
    """Column-level schema difference between baseline and candidate datasets."""

    column: str
    status: str
    baseline_type: str | None = None
    candidate_type: str | None = None


@dataclass(frozen=True)
class NumericComparison:
    """Statistical delta summary for a shared numeric column."""

    column: str
    baseline_count: int
    candidate_count: int
    baseline_mean: float | None
    candidate_mean: float | None
    mean_delta: float | None
    mean_pct_change: float | None
    baseline_median: float | None
    candidate_median: float | None
    median_delta: float | None
    baseline_std_dev: float | None
    candidate_std_dev: float | None
    baseline_missing_pct: float
    candidate_missing_pct: float
    missing_pct_delta: float


@dataclass(frozen=True)
class CategoricalComparison:
    """Distribution delta summary for a shared non-numeric column."""

    column: str
    baseline_unique: int
    candidate_unique: int
    baseline_mode: str | None
    candidate_mode: str | None
    mode_changed: bool
    baseline_missing_pct: float
    candidate_missing_pct: float
    missing_pct_delta: float
    new_categories: list[str] = field(default_factory=list)
    dropped_categories: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetComparisonReport:
    """Multi-dataset comparison across schema, completeness, and distributions."""

    baseline_name: str
    candidate_name: str
    baseline_rows: int
    candidate_rows: int
    row_delta: int
    row_pct_change: float | None
    baseline_columns: int
    candidate_columns: int
    baseline_completeness_pct: float
    candidate_completeness_pct: float
    completeness_delta_pct: float
    baseline_duplicates: int
    candidate_duplicates: int
    schema_changes: list[SchemaChange]
    shared_columns: list[str]
    numeric_comparisons: list[NumericComparison]
    categorical_comparisons: list[CategoricalComparison]
