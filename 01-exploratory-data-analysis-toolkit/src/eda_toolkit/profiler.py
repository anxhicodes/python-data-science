"""Statistical profiling, Tukey outlier detection, and Pearson correlation engine."""

from __future__ import annotations

from collections import Counter
import math
from statistics import mean, median, stdev, variance
from typing import Any

from .models import (
    CategoricalStats,
    ColumnProfile,
    ColumnType,
    DatasetProfile,
    DatasetTable,
    GroupBucket,
    GroupedAggregationReport,
    GroupNumericMetrics,
    NumericStats,
    ValidationError,
)


def _is_number(value: Any) -> bool:
    """Return True for int/float values excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated quantile q in [0, 1] on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_vals[low])
    weight = pos - low
    return float(sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * weight)


def _sample_skewness(vals: list[float], mean_val: float, std_val: float) -> float:
    """Compute adjusted Fisher-Pearson sample skewness."""
    n = len(vals)
    if n < 3 or std_val == 0.0:
        return 0.0
    m3 = sum(((x - mean_val) / std_val) ** 3 for x in vals)
    return round((n / ((n - 1) * (n - 2))) * m3, 4)


def _profile_numeric(values: list[Any], total_rows: int) -> NumericStats:
    """Compute descriptive statistics and IQR outlier bounds for a numeric column."""
    nums = sorted(float(v) for v in values if _is_number(v))
    count = len(nums)
    missing = total_rows - count
    missing_pct = round((missing / total_rows) * 100, 2) if total_rows else 0.0
    unique = len(set(nums))

    if count == 0:
        return NumericStats(
            count=0,
            missing=missing,
            missing_pct=missing_pct,
            unique=0,
            min_val=None,
            max_val=None,
            mean=None,
            median=None,
            std_dev=None,
            variance=None,
            q1=None,
            q3=None,
            iqr=None,
            skewness=None,
            outlier_lower_bound=None,
            outlier_upper_bound=None,
            outlier_count=0,
        )

    mean_val = float(mean(nums))
    med_val = float(median(nums))
    std_val = float(stdev(nums)) if count >= 2 else 0.0
    var_val = float(variance(nums)) if count >= 2 else 0.0
    q1 = _percentile(nums, 0.25)
    q3 = _percentile(nums, 0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = sum(1 for x in nums if x < lower or x > upper)
    skew = _sample_skewness(nums, mean_val, std_val)

    return NumericStats(
        count=count,
        missing=missing,
        missing_pct=missing_pct,
        unique=unique,
        min_val=round(nums[0], 4),
        max_val=round(nums[-1], 4),
        mean=round(mean_val, 4),
        median=round(med_val, 4),
        std_dev=round(std_val, 4),
        variance=round(var_val, 4),
        q1=round(q1, 4),
        q3=round(q3, 4),
        iqr=round(iqr, 4),
        skewness=skew,
        outlier_lower_bound=round(lower, 4),
        outlier_upper_bound=round(upper, 4),
        outlier_count=outliers,
    )


def _profile_categorical(
    values: list[Any],
    total_rows: int,
    dtype: ColumnType,
    top_k: int = 10,
) -> CategoricalStats:
    """Compute frequency distribution and mode statistics for non-numeric columns."""
    non_null = [v for v in values if v is not None]
    count = len(non_null)
    missing = total_rows - count
    missing_pct = round((missing / total_rows) * 100, 2) if total_rows else 0.0

    str_vals = [str(v) for v in non_null]
    counts = Counter(str_vals)
    unique = len(counts)
    # Deterministic ordering: highest count descending, then lexicographically
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    mode_val, mode_count = ordered[0] if ordered else (None, 0)

    min_date = min(str_vals) if dtype == ColumnType.DATE and str_vals else None
    max_date = max(str_vals) if dtype == ColumnType.DATE and str_vals else None

    return CategoricalStats(
        count=count,
        missing=missing,
        missing_pct=missing_pct,
        unique=unique,
        mode=mode_val,
        mode_count=mode_count,
        top_values=ordered[:top_k],
        min_date=min_date,
        max_date=max_date,
    )


def _pearson_correlation(col_a: list[Any], col_b: list[Any]) -> float | None:
    """Compute pairwise Pearson correlation across rows where both values are numeric."""
    pairs = [
        (float(a), float(b))
        for a, b in zip(col_a, col_b)
        if _is_number(a) and _is_number(b)
    ]
    if len(pairs) < 2:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in pairs)
    den_x = sum((x - mx) ** 2 for x in xs)
    den_y = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(den_x * den_y)
    if denom == 0.0:
        return None
    r = max(-1.0, min(1.0, num / denom))
    return round(r, 4)


def profile_dataset(table: DatasetTable, *, top_k: int = 10) -> DatasetProfile:
    """Generate a complete statistical profile for the given DatasetTable."""
    row_count = table.row_count
    column_count = table.column_count
    total_cells = row_count * column_count

    seen_rows: set[tuple[Any, ...]] = set()
    duplicate_count = 0
    total_missing = 0
    for row in table.rows:
        sig = tuple((type(row.get(col)).__name__, row.get(col)) for col in table.columns)
        if sig in seen_rows:
            duplicate_count += 1
        else:
            seen_rows.add(sig)
        total_missing += sum(1 for col in table.columns if row.get(col) is None)

    completeness_pct = (
        round(((total_cells - total_missing) / total_cells) * 100, 2)
        if total_cells
        else 100.0
    )

    col_profiles: list[ColumnProfile] = []
    numeric_cols: list[str] = []
    col_data_cache: dict[str, list[Any]] = {}

    for col in table.columns:
        dtype = table.inferred_types[col]
        vals = table.column_values(col)
        col_data_cache[col] = vals
        if dtype.is_numeric:
            numeric_cols.append(col)
            col_profiles.append(
                ColumnProfile(
                    name=col,
                    dtype=dtype,
                    total_rows=row_count,
                    numeric=_profile_numeric(vals, row_count),
                )
            )
        else:
            col_profiles.append(
                ColumnProfile(
                    name=col,
                    dtype=dtype,
                    total_rows=row_count,
                    categorical=_profile_categorical(vals, row_count, dtype, top_k=top_k),
                )
            )

    corr_matrix: list[list[float | None]] = []
    for col_i in numeric_cols:
        row_corr: list[float | None] = []
        for col_j in numeric_cols:
            row_corr.append(_pearson_correlation(col_data_cache[col_i], col_data_cache[col_j]))
        corr_matrix.append(row_corr)

    return DatasetProfile(
        source_name=table.source_name,
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_count,
        total_missing_cells=total_missing,
        completeness_pct=completeness_pct,
        columns=col_profiles,
        correlation_columns=numeric_cols,
        correlation_matrix=corr_matrix,
    )


def _compute_group_metrics(values: list[Any], bucket_size: int) -> GroupNumericMetrics:
    """Compute summary aggregations for one numeric column inside a group bucket."""
    nums = [float(v) for v in values if _is_number(v)]
    count = len(nums)
    missing = bucket_size - count
    if count == 0:
        return GroupNumericMetrics(
            count=0,
            missing=missing,
            total=None,
            mean=None,
            median=None,
            min_val=None,
            max_val=None,
            std_dev=None,
        )
    return GroupNumericMetrics(
        count=count,
        missing=missing,
        total=round(sum(nums), 4),
        mean=round(float(mean(nums)), 4),
        median=round(float(median(nums)), 4),
        min_val=round(min(nums), 4),
        max_val=round(max(nums), 4),
        std_dev=round(float(stdev(nums)), 4) if count >= 2 else 0.0,
    )


def aggregate_by_group(
    table: DatasetTable,
    group_by: str,
    *,
    numeric_columns: list[str] | None = None,
    include_missing: bool = False,
) -> GroupedAggregationReport:
    """Aggregate numeric column metrics grouped by values of a target column."""
    if group_by not in table.inferred_types:
        raise ValidationError(f"Unknown group-by column: '{group_by}'.")

    if numeric_columns is None:
        target_metrics = [
            col for col in table.columns if col != group_by and table.inferred_types[col].is_numeric
        ]
    else:
        target_metrics = []
        for col in numeric_columns:
            if col not in table.inferred_types:
                raise ValidationError(f"Unknown metric column: '{col}'.")
            if not table.inferred_types[col].is_numeric:
                raise ValidationError(
                    f"Metric column '{col}' is '{table.inferred_types[col].value}', expected numeric."
                )
            if col not in target_metrics:
                target_metrics.append(col)

    buckets: dict[str, list[dict[str, Any]]] = {}
    missing_group_rows = 0
    for row in table.rows:
        raw_key = row.get(group_by)
        if raw_key is None:
            missing_group_rows += 1
            if not include_missing:
                continue
            key_str = "(missing)"
        else:
            key_str = str(raw_key)
        buckets.setdefault(key_str, []).append(row)

    matched_rows = sum(len(rows) for rows in buckets.values())
    ordered_keys = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))

    groups: list[GroupBucket] = []
    for key in ordered_keys:
        bucket_rows = buckets[key]
        bucket_size = len(bucket_rows)
        share_pct = round((bucket_size / matched_rows) * 100, 2) if matched_rows else 0.0
        metrics_map = {
            col: _compute_group_metrics([r.get(col) for r in bucket_rows], bucket_size)
            for col in target_metrics
        }
        groups.append(
            GroupBucket(
                group_value=key,
                row_count=bucket_size,
                share_pct=share_pct,
                metrics=metrics_map,
            )
        )

    return GroupedAggregationReport(
        group_by=group_by,
        total_rows=table.row_count,
        matched_rows=matched_rows,
        missing_group_rows=missing_group_rows,
        numeric_columns=target_metrics,
        groups=groups,
    )
