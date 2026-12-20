"""Automated data-quality assertions and JSON contract validation."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .loader import try_parse_float
from .models import (
    ColumnType,
    DatasetTable,
    QualityCheckResult,
    QualityReport,
    QualityRule,
    ValidationError,
)

DATASET_LEVEL_RULES: frozenset[str] = frozenset({"min_rows", "no_duplicate_rows"})
COLUMN_LEVEL_RULES: frozenset[str] = frozenset(
    {
        "not_null",
        "unique",
        "min_value",
        "max_value",
        "allowed_values",
        "regex_match",
        "max_missing_ratio",
        "dtype_is",
    }
)
SUPPORTED_RULES: frozenset[str] = DATASET_LEVEL_RULES | COLUMN_LEVEL_RULES


def load_rules_from_json(path: Path | str) -> list[QualityRule]:
    """Load data-quality rules from a JSON contract file."""
    contract_path = Path(path)
    if not contract_path.exists() or not contract_path.is_file():
        raise ValidationError(f"Quality contract file does not exist: '{contract_path}'.")

    try:
        payload = json.loads(contract_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON in quality contract '{contract_path}': {exc}") from exc

    raw_rules = payload.get("rules") if isinstance(payload, dict) else payload
    if not isinstance(raw_rules, list):
        raise ValidationError("Quality contract must contain a JSON list or a 'rules' list.")

    rules: list[QualityRule] = []
    for index, item in enumerate(raw_rules, start=1):
        if not isinstance(item, dict):
            raise ValidationError(f"Rule #{index} must be a JSON object.")
        rule_type = item.get("rule_type")
        if not isinstance(rule_type, str) or rule_type not in SUPPORTED_RULES:
            raise ValidationError(
                f"Rule #{index} has unsupported rule_type '{rule_type}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_RULES))}."
            )
        column = item.get("column")
        if rule_type in COLUMN_LEVEL_RULES and (not isinstance(column, str) or not column.strip()):
            raise ValidationError(f"Rule #{index} ('{rule_type}') requires a 'column' name.")
        params = item.get("params") or {}
        if not isinstance(params, dict):
            raise ValidationError(f"Rule #{index} 'params' must be an object.")
        description = str(item.get("description", ""))
        rules.append(
            QualityRule(
                rule_type=rule_type,
                column=column,
                params=params,
                description=description,
            )
        )
    return rules


def _require_column(table: DatasetTable, column: str | None, rule_type: str) -> str:
    if not column:
        raise ValidationError(f"Rule '{rule_type}' requires a column name.")
    if column not in table.inferred_types:
        raise ValidationError(f"Rule '{rule_type}' references unknown column '{column}'.")
    return column


def _evaluate_rule(table: DatasetTable, rule: QualityRule) -> QualityCheckResult:
    """Evaluate a single QualityRule against a DatasetTable."""
    rt = rule.rule_type
    if rt == "min_rows":
        minimum = rule.params.get("min")
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
            raise ValidationError("Rule 'min_rows' requires non-negative integer param 'min'.")
        passed = table.row_count >= minimum
        return QualityCheckResult(
            rule_type=rt,
            column=None,
            passed=passed,
            failed_count=0 if passed else (minimum - table.row_count),
            message=(
                f"Row count {table.row_count} >= {minimum}."
                if passed
                else f"Row count {table.row_count} is below minimum {minimum}."
            ),
        )

    if rt == "no_duplicate_rows":
        seen: set[tuple[Any, ...]] = set()
        dup_rows: list[str] = []
        for idx, row in enumerate(table.rows, start=1):
            sig = tuple((type(row.get(c)).__name__, row.get(c)) for c in table.columns)
            if sig in seen:
                dup_rows.append(f"row {idx}")
            else:
                seen.add(sig)
        passed = len(dup_rows) == 0
        return QualityCheckResult(
            rule_type=rt,
            column=None,
            passed=passed,
            failed_count=len(dup_rows),
            message=(
                "No duplicate rows found."
                if passed
                else f"Found {len(dup_rows)} duplicate row(s)."
            ),
            sample_failures=dup_rows[:5],
        )

    col = _require_column(table, rule.column, rt)
    values = table.column_values(col)

    if rt == "not_null":
        failures = [f"row {i}" for i, v in enumerate(values, start=1) if v is None]
        passed = len(failures) == 0
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=len(failures),
            message=(
                f"Column '{col}' has zero null values."
                if passed
                else f"Column '{col}' has {len(failures)} null value(s)."
            ),
            sample_failures=failures[:5],
        )

    if rt == "unique":
        seen_vals: set[Any] = set()
        failures = []
        for idx, val in enumerate(values, start=1):
            if val is None:
                continue
            key = (type(val).__name__, val)
            if key in seen_vals:
                failures.append(f"row {idx}: {val}")
            else:
                seen_vals.add(key)
        passed = len(failures) == 0
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=len(failures),
            message=(
                f"Non-null values in '{col}' are unique."
                if passed
                else f"Column '{col}' has {len(failures)} duplicate value(s)."
            ),
            sample_failures=failures[:5],
        )

    if rt in ("min_value", "max_value"):
        bound_key = "min" if rt == "min_value" else "max"
        bound = try_parse_float(rule.params.get(bound_key))
        if bound is None:
            raise ValidationError(f"Rule '{rt}' requires numeric param '{bound_key}'.")
        failures = []
        for idx, val in enumerate(values, start=1):
            if val is None:
                continue
            num = try_parse_float(val)
            if num is None or (rt == "min_value" and num < bound) or (rt == "max_value" and num > bound):
                failures.append(f"row {idx}: {val}")
        passed = len(failures) == 0
        cmp_label = ">=" if rt == "min_value" else "<="
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=len(failures),
            message=(
                f"All non-null values in '{col}' are {cmp_label} {bound}."
                if passed
                else f"Column '{col}' has {len(failures)} value(s) violating {cmp_label} {bound}."
            ),
            sample_failures=failures[:5],
        )

    if rt == "allowed_values":
        allowed = rule.params.get("values")
        if not isinstance(allowed, list) or not allowed:
            raise ValidationError("Rule 'allowed_values' requires a non-empty list param 'values'.")
        allowed_set = {str(v) for v in allowed}
        failures = [
            f"row {idx}: {val}"
            for idx, val in enumerate(values, start=1)
            if val is not None and str(val) not in allowed_set
        ]
        passed = len(failures) == 0
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=len(failures),
            message=(
                f"All non-null values in '{col}' match allowed set."
                if passed
                else f"Column '{col}' has {len(failures)} unexpected value(s)."
            ),
            sample_failures=failures[:5],
        )

    if rt == "regex_match":
        pattern = rule.params.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValidationError("Rule 'regex_match' requires a non-empty string param 'pattern'.")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ValidationError(f"Invalid regex pattern '{pattern}': {exc}") from exc
        failures = [
            f"row {idx}: {val}"
            for idx, val in enumerate(values, start=1)
            if val is not None and not compiled.match(str(val))
        ]
        passed = len(failures) == 0
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=len(failures),
            message=(
                f"All non-null values in '{col}' match pattern '{pattern}'."
                if passed
                else f"Column '{col}' has {len(failures)} value(s) not matching '{pattern}'."
            ),
            sample_failures=failures[:5],
        )

    if rt == "max_missing_ratio":
        max_ratio = try_parse_float(rule.params.get("max_ratio"))
        if max_ratio is None or not (0.0 <= max_ratio <= 1.0):
            raise ValidationError("Rule 'max_missing_ratio' requires param 'max_ratio' in [0.0, 1.0].")
        missing_count = sum(1 for v in values if v is None)
        ratio = (missing_count / len(values)) if values else 0.0
        passed = ratio <= max_ratio
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=0 if passed else missing_count,
            message=(
                f"Column '{col}' missing ratio {ratio:.2%} <= {max_ratio:.2%}."
                if passed
                else f"Column '{col}' missing ratio {ratio:.2%} exceeds {max_ratio:.2%}."
            ),
        )

    if rt == "dtype_is":
        expected = rule.params.get("dtype")
        valid_dtypes = {dt.value for dt in ColumnType}
        if expected not in valid_dtypes:
            raise ValidationError(
                f"Rule 'dtype_is' expects 'dtype' in {sorted(valid_dtypes)}, got '{expected}'."
            )
        actual = table.inferred_types[col].value
        passed = actual == expected
        return QualityCheckResult(
            rule_type=rt,
            column=col,
            passed=passed,
            failed_count=0 if passed else 1,
            message=(
                f"Column '{col}' has inferred dtype '{actual}'."
                if passed
                else f"Column '{col}' has dtype '{actual}', expected '{expected}'."
            ),
        )

    raise ValidationError(f"Unsupported rule_type '{rt}'.")


def validate_table(table: DatasetTable, rules: list[QualityRule]) -> QualityReport:
    """Evaluate all QualityRule checks and return an aggregate QualityReport."""
    results = [_evaluate_rule(table, rule) for rule in rules]
    passed_checks = sum(1 for res in results if res.passed)
    failed_checks = len(results) - passed_checks
    return QualityReport(
        total_checks=len(results),
        passed_checks=passed_checks,
        failed_checks=failed_checks,
        passed=(failed_checks == 0),
        results=results,
    )
