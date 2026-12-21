"""Unit tests for statistical profiling, outliers, and correlations."""

from pathlib import Path
import tempfile
import unittest

from eda_toolkit.loader import load_csv
from eda_toolkit.models import ValidationError
from eda_toolkit.profiler import aggregate_by_group, profile_dataset


class TestProfiler(unittest.TestCase):
    def test_numeric_stats_tukey_outliers_and_pearson_correlation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "metrics.csv"
            csv_path.write_text(
                "x,y,grp,day\n"
                "1,2,A,2026-01-01\n"
                "2,4,A,2026-01-02\n"
                "3,6,B,2026-01-03\n"
                "4,8,A,2026-01-04\n"
                "5,10,B,2026-01-05\n"
                "50,100,A,2026-01-06\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)
            profile = profile_dataset(table)

            self.assertEqual(profile.row_count, 6)
            self.assertEqual(profile.completeness_pct, 100.0)
            self.assertEqual(profile.duplicate_row_count, 0)

            x_prof = profile.columns[0].numeric
            assert x_prof is not None
            self.assertEqual(x_prof.min_val, 1.0)
            self.assertEqual(x_prof.max_val, 50.0)
            self.assertEqual(x_prof.median, 3.5)
            self.assertEqual(x_prof.outlier_count, 1)

            grp_prof = profile.columns[2].categorical
            assert grp_prof is not None
            self.assertEqual(grp_prof.mode, "A")
            self.assertEqual(grp_prof.mode_count, 4)

            date_prof = profile.columns[3].categorical
            assert date_prof is not None
            self.assertEqual(date_prof.min_date, "2026-01-01")
            self.assertEqual(date_prof.max_date, "2026-01-06")

            self.assertEqual(profile.correlation_columns, ["x", "y"])
            self.assertEqual(profile.correlation_matrix[0][0], 1.0)
            self.assertEqual(profile.correlation_matrix[0][1], 1.0)

    def test_aggregate_by_group_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "grouped.csv"
            csv_path.write_text(
                "region,category,revenue,units\n"
                "North,Tech,100.0,2\n"
                "North,Tech,200.0,4\n"
                "South,Home,50.0,1\n"
                ",Home,25.0,1\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)

            report = aggregate_by_group(table, "region")
            self.assertEqual(report.total_rows, 4)
            self.assertEqual(report.matched_rows, 3)
            self.assertEqual(report.missing_group_rows, 1)
            self.assertEqual(report.numeric_columns, ["revenue", "units"])
            self.assertEqual([g.group_value for g in report.groups], ["North", "South"])

            north = report.groups[0]
            self.assertEqual(north.row_count, 2)
            self.assertEqual(north.share_pct, 66.67)
            self.assertEqual(north.metrics["revenue"].total, 300.0)
            self.assertEqual(north.metrics["revenue"].mean, 150.0)
            self.assertEqual(north.metrics["units"].total, 6.0)

            with_missing = aggregate_by_group(
                table, "region", numeric_columns=["revenue"], include_missing=True
            )
            self.assertEqual(with_missing.matched_rows, 4)
            self.assertEqual(with_missing.numeric_columns, ["revenue"])
            self.assertIn("(missing)", [g.group_value for g in with_missing.groups])

            with self.assertRaises(ValidationError):
                aggregate_by_group(table, "missing_col")
            with self.assertRaises(ValidationError):
                aggregate_by_group(table, "region", numeric_columns=["category"])


if __name__ == "__main__":
    unittest.main()
