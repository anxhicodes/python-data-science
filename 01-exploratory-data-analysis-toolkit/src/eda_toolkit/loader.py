"""CSV ingestion, missing-value normalization, and column type inference."""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
import re
from typing import Any, Iterable

from .models import ColumnType, DatasetTable, ValidationError

DEFAULT_MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "nil"}
)

_TRUE_TOKENS: frozenset[str] = frozenset({"true", "yes", "y"})
_FALSE_TOKENS: frozenset[str] = frozenset({"false", "no", "n"})
_INT_PATTERN = re.compile(r"^[+-]?\d+$")
_DATE_SLASH_PATTERN = re.compile(r"^(\d{4})/(\d{2})/(\d{2})$")


def is_missing(value: Any, missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS) -> bool:
    """Return True if a cell value represents a missing/null entry."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in missing_tokens
    return False


def try_parse_int(value: Any) -> int | None:
    """Parse an integer value strictly (rejecting booleans and decimals)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        if _INT_PATTERN.match(stripped):
            return int(stripped)
    return None


def try_parse_float(value: Any) -> float | None:
    """Parse a finite floating-point number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def try_parse_bool(value: Any) -> bool | None:
    """Parse explicit boolean tokens (true/false, yes/no, y/n)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_TOKENS:
            return True
        if lowered in _FALSE_TOKENS:
            return False
    return None


def try_parse_date(value: Any) -> str | None:
    """Parse YYYY-MM-DD or YYYY/MM/DD dates into normalized ISO YYYY-MM-DD strings."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        stripped = value.strip()
        match = _DATE_SLASH_PATTERN.match(stripped)
        if match:
            stripped = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        if len(stripped) == 10 and stripped[4] == "-" and stripped[7] == "-":
            try:
                return date.fromisoformat(stripped).isoformat()
            except ValueError:
                return None
    return None


def parse_typed_value(value: Any, dtype: ColumnType) -> tuple[Any, bool]:
    """Attempt to convert a value into the target ColumnType.

    Returns (converted_value, succeeded). Missing values return (None, True).
    """
    if value is None:
        return None, True
    if dtype == ColumnType.INTEGER:
        parsed = try_parse_int(value)
        return (parsed, True) if parsed is not None else (value, False)
    if dtype == ColumnType.FLOAT:
        parsed_f = try_parse_float(value)
        return (parsed_f, True) if parsed_f is not None else (value, False)
    if dtype == ColumnType.BOOLEAN:
        parsed_b = try_parse_bool(value)
        return (parsed_b, True) if parsed_b is not None else (value, False)
    if dtype == ColumnType.DATE:
        parsed_d = try_parse_date(value)
        return (parsed_d, True) if parsed_d is not None else (value, False)
    if isinstance(value, str):
        return value, True
    return str(value), True


def infer_column_type(
    values: Iterable[Any],
    dominant_threshold: float = 0.8,
) -> ColumnType:
    """Infer the most appropriate ColumnType from non-missing column values."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return ColumnType.CATEGORICAL

    total = len(non_null)
    checks: list[tuple[ColumnType, Any]] = [
        (ColumnType.INTEGER, try_parse_int),
        (ColumnType.FLOAT, try_parse_float),
        (ColumnType.BOOLEAN, try_parse_bool),
        (ColumnType.DATE, try_parse_date),
    ]
    for dtype, parser in checks:
        matched = sum(1 for item in non_null if parser(item) is not None)
        if matched / total >= dominant_threshold:
            return dtype

    normalized_text = [str(item).strip() for item in non_null]
    unique_count = len(set(normalized_text))
    if unique_count <= 20 or (unique_count / total) <= 0.6:
        return ColumnType.CATEGORICAL
    return ColumnType.TEXT


def load_csv(
    path: Path | str,
    *,
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    dominant_threshold: float = 0.8,
) -> DatasetTable:
    """Load a CSV file into a DatasetTable with inferred column types."""
    csv_path = Path(path)
    if not csv_path.exists() or not csv_path.is_file():
        raise ValidationError(f"Input CSV file does not exist: '{csv_path}'.")
    if not (0.5 <= dominant_threshold <= 1.0):
        raise ValidationError("dominant_threshold must be between 0.5 and 1.0.")

    with csv_path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            raw_headers = next(reader)
        except StopIteration as exc:
            raise ValidationError(f"CSV file '{csv_path}' is empty.") from exc

        columns = [header.strip() for header in raw_headers]
        if not columns or any(not col for col in columns):
            raise ValidationError("CSV header contains an empty column name.")
        if len(set(columns)) != len(columns):
            raise ValidationError("CSV header contains duplicate column names.")

        raw_rows: list[dict[str, Any]] = []
        for line_num, raw_row in enumerate(reader, start=2):
            if not raw_row:
                continue
            if len(raw_row) > len(columns):
                raise ValidationError(
                    f"Row {line_num} has {len(raw_row)} columns, expected {len(columns)}."
                )
            padded = list(raw_row) + [""] * (len(columns) - len(raw_row))
            row_dict: dict[str, Any] = {}
            for col, cell in zip(columns, padded):
                row_dict[col] = None if is_missing(cell, missing_tokens) else cell
            raw_rows.append(row_dict)

    inferred_types: dict[str, ColumnType] = {}
    for col in columns:
        inferred_types[col] = infer_column_type(
            (row[col] for row in raw_rows),
            dominant_threshold=dominant_threshold,
        )

    typed_rows: list[dict[str, Any]] = []
    for raw_row in raw_rows:
        typed_row: dict[str, Any] = {}
        for col in columns:
            converted, _ = parse_typed_value(raw_row[col], inferred_types[col])
            typed_row[col] = converted
        typed_rows.append(typed_row)

    return DatasetTable(
        columns=columns,
        rows=typed_rows,
        inferred_types=inferred_types,
        source_name=csv_path.name,
    )
