"""Unit tests for CSV ingestion and column type inference."""

from pathlib import Path
import tempfile
import unittest

from eda_toolkit.loader import infer_column_type, load_csv
from eda_toolkit.models import ColumnType, ValidationError


class TestLoader(unittest.TestCase):
    def test_infer_column_types(self) -> None:
        self.assertEqual(infer_column_type(["1", "2", "3", None]), ColumnType.INTEGER)
        self.assertEqual(infer_column_type(["1.5", "2", "3.25"]), ColumnType.FLOAT)
        self.assertEqual(infer_column_type(["true", "false", "yes"]), ColumnType.BOOLEAN)
        self.assertEqual(infer_column_type(["2026-01-01", "2026/01/05"]), ColumnType.DATE)
        self.assertEqual(infer_column_type(["North", "South", "North", "East"]), ColumnType.CATEGORICAL)

    def test_load_csv_parses_types_and_missing_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            csv_path.write_text(
                "id,score,active,joined,region\n"
                "1,95.5,true,2026-01-01,North\n"
                "2,NA,false,2026/01/02,South\n"
                "3,88.0,yes,null,North\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)
            self.assertEqual(table.row_count, 3)
            self.assertEqual(table.inferred_types["id"], ColumnType.INTEGER)
            self.assertEqual(table.inferred_types["score"], ColumnType.FLOAT)
            self.assertEqual(table.inferred_types["active"], ColumnType.BOOLEAN)
            self.assertEqual(table.inferred_types["joined"], ColumnType.DATE)
            self.assertIsNone(table.rows[1]["score"])
            self.assertEqual(table.rows[1]["joined"], "2026-01-02")
            self.assertIsNone(table.rows[2]["joined"])

    def test_load_csv_rejects_duplicate_headers_and_extra_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dup_path = Path(tmpdir) / "dup.csv"
            dup_path.write_text("a,a\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_csv(dup_path)

            ragged_path = Path(tmpdir) / "ragged.csv"
            ragged_path.write_text("a,b\n1,2,3\n", encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_csv(ragged_path)


if __name__ == "__main__":
    unittest.main()
