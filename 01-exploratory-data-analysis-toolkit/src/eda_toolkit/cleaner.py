"""Deterministic data cleaning, type coercion, deduplication, and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, median
from typing import Any

from .loader import DEFAULT_MISSING_TOKENS, is_missing, parse_typed_value
from .models import (
    CleaningAction,
    CleaningConfig,
    CleaningReport,
    ColumnType,
    DatasetTable,
)


def _row_signature(row: dict[str, Any], columns: list[str]) -> tuple[Any, ...]:
    """Build a hashable key representing a row across all columns."""
    return tuple((type(row.get(col)).__name__, row.get(col)) for col in columns)


def _compute_numeric_fill(values: list[float | int], strategy: str, is_int: bool) -> float | int:
    """Compute a deterministic numeric imputation value."""
    if strategy == "zero":
        return 0 if is_int else 0.0
    if not values:
        return 0 if is_int else 0.0
    fill = float(mean(values)) if strategy == "mean" else float(median(values))
    if is_int and fill.is_integer():
        return int(fill)
    return round(fill, 4)


def _compute_categorical_fill(values: list[Any], strategy: str) -> Any:
    """Compute a deterministic categorical/text imputation value."""
    if strategy == "unknown" or not values:
        return "unknown"
    counts: dict[Any, int] = {}
    for val in values:
        counts[val] = counts.get(val, 0) + 1
    # Deterministic tie-breaking by string representation
    return min(counts.keys(), key=lambda key: (-counts[key], str(key)))


def clean_table(
    table: DatasetTable,
    config: CleaningConfig | None = None,
) -> tuple[DatasetTable, CleaningReport]:
    """Apply deterministic cleaning steps and return a new DatasetTable + audit report."""
    cfg = config or CleaningConfig()
    cfg.validate()

    actions: list[CleaningAction] = []
    cells_trimmed = 0
    cells_coerced_to_null = 0
    rows_dropped_missing = 0
    duplicates_removed = 0
    cells_imputed = 0

    working_rows: list[dict[str, Any]] = []
    for row in table.rows:
        cleaned_row = dict(row)
        if cfg.trim_whitespace:
            for col in table.columns:
                val = cleaned_row.get(col)
                if isinstance(val, str):
                    stripped = val.strip()
                    if stripped != val:
                        cells_trimmed += 1
                    cleaned_row[col] = None if is_missing(stripped, DEFAULT_MISSING_TOKENS) else stripped

        if cfg.coerce_invalid_types:
            for col in table.columns:
                dtype = table.inferred_types[col]
                val = cleaned_row.get(col)
                if val is None:
                    continue
                converted, ok = parse_typed_value(val, dtype)
                if ok:
                    cleaned_row[col] = converted
                else:
                    cleaned_row[col] = None
                    cells_coerced_to_null += 1

        working_rows.append(cleaned_row)

    if cells_trimmed:
        actions.append(
            CleaningAction(
                column="*",
                action="trim_whitespace",
                count=cells_trimmed,
                detail=f"Trimmed leading/trailing whitespace in {cells_trimmed} cell(s).",
            )
        )
    if cells_coerced_to_null:
        actions.append(
            CleaningAction(
                column="*",
                action="coerce_invalid_types",
                count=cells_coerced_to_null,
                detail=f"Coerced {cells_coerced_to_null} unparseable cell(s) to null.",
            )
        )

    if cfg.drop_missing_threshold is not None and table.column_count > 0:
        kept_rows: list[dict[str, Any]] = []
        for row in working_rows:
            missing_count = sum(1 for col in table.columns if row.get(col) is None)
            ratio = missing_count / table.column_count
            if ratio > cfg.drop_missing_threshold:
                rows_dropped_missing += 1
            else:
                kept_rows.append(row)
        working_rows = kept_rows
        if rows_dropped_missing:
            actions.append(
                CleaningAction(
                    column="*",
                    action="drop_sparse_rows",
                    count=rows_dropped_missing,
                    detail=(
                        f"Dropped {rows_dropped_missing} row(s) with missing ratio "
                        f"> {cfg.drop_missing_threshold:.2f}."
                    ),
                )
            )

    if cfg.drop_duplicates:
        seen: set[tuple[Any, ...]] = set()
        deduped_rows: list[dict[str, Any]] = []
        for row in working_rows:
            sig = _row_signature(row, table.columns)
            if sig in seen:
                duplicates_removed += 1
            else:
                seen.add(sig)
                deduped_rows.append(row)
        working_rows = deduped_rows
        if duplicates_removed:
            actions.append(
                CleaningAction(
                    column="*",
                    action="drop_duplicates",
                    count=duplicates_removed,
                    detail=f"Removed {duplicates_removed} exact duplicate row(s).",
                )
            )

    updated_types = dict(table.inferred_types)
    for col in table.columns:
        dtype = updated_types[col]
        if dtype.is_numeric and cfg.impute_numeric is not None:
            valid_nums = [
                row[col]
                for row in working_rows
                if isinstance(row.get(col), (int, float)) and not isinstance(row.get(col), bool)
            ]
            missing_indices = [
                idx for idx, row in enumerate(working_rows) if row.get(col) is None
            ]
            if missing_indices:
                fill_val = _compute_numeric_fill(
                    valid_nums,
                    cfg.impute_numeric,
                    is_int=(dtype == ColumnType.INTEGER),
                )
                if isinstance(fill_val, float) and dtype == ColumnType.INTEGER:
                    updated_types[col] = ColumnType.FLOAT
                for idx in missing_indices:
                    working_rows[idx][col] = fill_val
                cells_imputed += len(missing_indices)
                actions.append(
                    CleaningAction(
                        column=col,
                        action=f"impute_{cfg.impute_numeric}",
                        count=len(missing_indices),
                        detail=f"Imputed {len(missing_indices)} missing value(s) in '{col}' with {fill_val}.",
                    )
                )
        elif not dtype.is_numeric and cfg.impute_categorical is not None:
            valid_vals = [row[col] for row in working_rows if row.get(col) is not None]
            missing_indices = [
                idx for idx, row in enumerate(working_rows) if row.get(col) is None
            ]
            if missing_indices:
                fill_val = _compute_categorical_fill(valid_vals, cfg.impute_categorical)
                for idx in missing_indices:
                    working_rows[idx][col] = fill_val
                cells_imputed += len(missing_indices)
                actions.append(
                    CleaningAction(
                        column=col,
                        action=f"impute_{cfg.impute_categorical}",
                        count=len(missing_indices),
                        detail=f"Imputed {len(missing_indices)} missing value(s) in '{col}' with '{fill_val}'.",
                    )
                )

    cleaned_table = DatasetTable(
        columns=list(table.columns),
        rows=working_rows,
        inferred_types=updated_types,
        source_name=table.source_name,
    )
    report = CleaningReport(
        input_rows=table.row_count,
        output_rows=cleaned_table.row_count,
        duplicates_removed=duplicates_removed,
        rows_dropped_missing=rows_dropped_missing,
        cells_trimmed=cells_trimmed,
        cells_imputed=cells_imputed,
        cells_coerced_to_null=cells_coerced_to_null,
        actions=actions,
    )
    return cleaned_table, report


def write_csv(table: DatasetTable, output_path: Path | str) -> Path:
    """Write a DatasetTable to a UTF-8 CSV file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.columns)
        for row in table.rows:
            writer.writerow(
                ["" if row.get(col) is None else str(row[col]) for col in table.columns]
            )
    return target
