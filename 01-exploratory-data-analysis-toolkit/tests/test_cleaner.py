"""Unit tests for deterministic data cleaning and CSV writing."""

from pathlib import Path
import tempfile
import unittest

from eda_toolkit.cleaner import clean_table, write_csv
from eda_toolkit.loader import load_csv
from eda_toolkit.models import CleaningConfig, ValidationError


class TestCleaner(unittest.TestCase):
    def test_clean_table_trims_coerces_deduplicates_and_imputes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "dirty.csv"
            csv_path.write_text(
                "id,region,amount\n"
                "1, North ,10.0\n"
                "1,North,10.0\n"
                "2,South,bad_num\n"
                "3,,20.0\n"
                "4,East,30.0\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)
            cfg = CleaningConfig(
                trim_whitespace=True,
                drop_duplicates=True,
                coerce_invalid_types=True,
                impute_numeric="median",
                impute_categorical="mode",
            )
            cleaned, report = clean_table(table, cfg)

            self.assertEqual(report.input_rows, 5)
            self.assertEqual(report.duplicates_removed, 1)
            self.assertEqual(report.cells_trimmed, 1)
            self.assertEqual(report.cells_coerced_to_null, 1)
            self.assertEqual(report.cells_imputed, 2)
            self.assertEqual(report.output_rows, 4)

            # Median of [10.0, 20.0, 30.0] is 20.0
            self.assertEqual(cleaned.rows[1]["amount"], 20.0)
            # Mode of ['North', 'South', 'East'] tie-breaks lexicographically -> 'East'
            self.assertEqual(cleaned.rows[2]["region"], "East")

            out_csv = Path(tmpdir) / "cleaned.csv"
            write_csv(cleaned, out_csv)
            reloaded = load_csv(out_csv)
            self.assertEqual(reloaded.row_count, 4)

    def test_drop_missing_threshold_and_invalid_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sparse.csv"
            csv_path.write_text("a,b,c\n1,2,3\n4,,\n", encoding="utf-8")
            table = load_csv(csv_path)
            cleaned, report = clean_table(table, CleaningConfig(drop_missing_threshold=0.5))
            self.assertEqual(report.rows_dropped_missing, 1)
            self.assertEqual(cleaned.row_count, 1)

            with self.assertRaises(ValidationError):
                clean_table(table, CleaningConfig(impute_numeric="invalid"))


if __name__ == "__main__":
    unittest.main()
