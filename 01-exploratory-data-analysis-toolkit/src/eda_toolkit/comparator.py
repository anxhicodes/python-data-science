"""Multi-dataset comparison engine for schema, completeness, and distribution shifts."""

from __future__ import annotations

from .models import (
    CategoricalComparison,
    ColumnProfile,
    DatasetComparisonReport,
    DatasetProfile,
    DatasetTable,
    NumericComparison,
    SchemaChange,
)
from .profiler import profile_dataset


def _safe_pct_change(baseline_val: float | None, candidate_val: float | None) -> float | None:
    """Compute percentage change from baseline to candidate when baseline is non-zero."""
    if baseline_val is None or candidate_val is None or baseline_val == 0:
        return None
    return round(((candidate_val - baseline_val) / abs(baseline_val)) * 100, 2)


def _safe_delta(baseline_val: float | None, candidate_val: float | None) -> float | None:
    """Compute rounded arithmetic difference (candidate - baseline)."""
    if baseline_val is None or candidate_val is None:
        return None
    return round(candidate_val - baseline_val, 4)


def _unique_non_null_strings(table: DatasetTable, column: str) -> set[str]:
    """Return all unique stringified non-null values for a column."""
    return {str(val) for val in table.column_values(column) if val is not None}


def compare_datasets(
    baseline: DatasetTable,
    candidate: DatasetTable,
    *,
    baseline_profile: DatasetProfile | None = None,
    candidate_profile: DatasetProfile | None = None,
) -> DatasetComparisonReport:
    """Compare a baseline DatasetTable against a candidate DatasetTable."""
    base_prof = baseline_profile or profile_dataset(baseline)
    cand_prof = candidate_profile or profile_dataset(candidate)

    base_col_map: dict[str, ColumnProfile] = {c.name: c for c in base_prof.columns}
    cand_col_map: dict[str, ColumnProfile] = {c.name: c for c in cand_prof.columns}

    schema_changes: list[SchemaChange] = []
    shared_columns: list[str] = []

    for col in baseline.columns:
        if col not in cand_col_map:
            schema_changes.append(
                SchemaChange(
                    column=col,
                    status="removed",
                    baseline_type=base_col_map[col].dtype.value,
                    candidate_type=None,
                )
            )
            continue

        base_type = base_col_map[col].dtype
        cand_type = cand_col_map[col].dtype
        if base_type != cand_type:
            schema_changes.append(
                SchemaChange(
                    column=col,
                    status="type_changed",
                    baseline_type=base_type.value,
                    candidate_type=cand_type.value,
                )
            )
        else:
            shared_columns.append(col)

    for col in candidate.columns:
        if col not in base_col_map:
            schema_changes.append(
                SchemaChange(
                    column=col,
                    status="added",
                    baseline_type=None,
                    candidate_type=cand_col_map[col].dtype.value,
                )
            )

    numeric_comparisons: list[NumericComparison] = []
    categorical_comparisons: list[CategoricalComparison] = []

    for col in shared_columns:
        b_col = base_col_map[col]
        c_col = cand_col_map[col]
        if b_col.numeric is not None and c_col.numeric is not None:
            bn = b_col.numeric
            cn = c_col.numeric
            numeric_comparisons.append(
                NumericComparison(
                    column=col,
                    baseline_count=bn.count,
                    candidate_count=cn.count,
                    baseline_mean=bn.mean,
                    candidate_mean=cn.mean,
                    mean_delta=_safe_delta(bn.mean, cn.mean),
                    mean_pct_change=_safe_pct_change(bn.mean, cn.mean),
                    baseline_median=bn.median,
                    candidate_median=cn.median,
                    median_delta=_safe_delta(bn.median, cn.median),
                    baseline_std_dev=bn.std_dev,
                    candidate_std_dev=cn.std_dev,
                    baseline_missing_pct=bn.missing_pct,
                    candidate_missing_pct=cn.missing_pct,
                    missing_pct_delta=round(cn.missing_pct - bn.missing_pct, 2),
                )
            )
        elif b_col.categorical is not None and c_col.categorical is not None:
            bc = b_col.categorical
            cc = c_col.categorical
            base_vals = _unique_non_null_strings(baseline, col)
            cand_vals = _unique_non_null_strings(candidate, col)
            categorical_comparisons.append(
                CategoricalComparison(
                    column=col,
                    baseline_unique=bc.unique,
                    candidate_unique=cc.unique,
                    baseline_mode=bc.mode,
                    candidate_mode=cc.mode,
                    mode_changed=bc.mode != cc.mode,
                    baseline_missing_pct=bc.missing_pct,
                    candidate_missing_pct=cc.missing_pct,
                    missing_pct_delta=round(cc.missing_pct - bc.missing_pct, 2),
                    new_categories=sorted(cand_vals - base_vals),
                    dropped_categories=sorted(base_vals - cand_vals),
                )
            )

    row_delta = cand_prof.row_count - base_prof.row_count
    row_pct_change = _safe_pct_change(float(base_prof.row_count), float(cand_prof.row_count))
    completeness_delta = round(cand_prof.completeness_pct - base_prof.completeness_pct, 2)

    return DatasetComparisonReport(
        baseline_name=base_prof.source_name or "baseline",
        candidate_name=cand_prof.source_name or "candidate",
        baseline_rows=base_prof.row_count,
        candidate_rows=cand_prof.row_count,
        row_delta=row_delta,
        row_pct_change=row_pct_change,
        baseline_columns=base_prof.column_count,
        candidate_columns=cand_prof.column_count,
        baseline_completeness_pct=base_prof.completeness_pct,
        candidate_completeness_pct=cand_prof.completeness_pct,
        completeness_delta_pct=completeness_delta,
        baseline_duplicates=base_prof.duplicate_row_count,
        candidate_duplicates=cand_prof.duplicate_row_count,
        schema_changes=schema_changes,
        shared_columns=shared_columns,
        numeric_comparisons=numeric_comparisons,
        categorical_comparisons=categorical_comparisons,
    )
