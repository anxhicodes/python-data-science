"""Unit tests for multi-dataset comparison and comparison report renderers."""

import json
from pathlib import Path
import tempfile
import unittest

from eda_toolkit.comparator import compare_datasets
from eda_toolkit.loader import load_csv
from eda_toolkit.reporter import (
    render_comparison_html,
    render_comparison_markdown,
    write_comparison_json,
)


class TestComparator(unittest.TestCase):
    def test_compare_datasets_detects_schema_and_distribution_shifts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base_csv = tmp / "baseline.csv"
            cand_csv = tmp / "candidate.csv"

            base_csv.write_text(
                "id,region,amount,legacy_code,mixed_col\n"
                "1,North,10.0,A1,10\n"
                "2,North,20.0,A2,20\n"
                "3,South,,A3,30\n"
                "4,East,30.0,A4,40\n",
                encoding="utf-8",
            )
            cand_csv.write_text(
                "id,region,amount,channel,mixed_col\n"
                "1,South,25.0,web,alpha\n"
                "2,South,35.0,mobile,beta\n"
                "3,West,45.0,web,gamma\n"
                "4,West,55.0,app,delta\n"
                "5,South,40.0,web,epsilon\n",
                encoding="utf-8",
            )

            base_table = load_csv(base_csv)
            cand_table = load_csv(cand_csv)
            report = compare_datasets(base_table, cand_table)

            self.assertEqual(report.baseline_rows, 4)
            self.assertEqual(report.candidate_rows, 5)
            self.assertEqual(report.row_delta, 1)
            self.assertEqual(report.row_pct_change, 25.0)
            self.assertGreater(report.completeness_delta_pct, 0.0)

            changes = {c.column: c for c in report.schema_changes}
            self.assertEqual(changes["legacy_code"].status, "removed")
            self.assertEqual(changes["channel"].status, "added")
            self.assertEqual(changes["mixed_col"].status, "type_changed")
            self.assertEqual(changes["mixed_col"].baseline_type, "integer")
            self.assertEqual(changes["mixed_col"].candidate_type, "categorical")

            num_map = {n.column: n for n in report.numeric_comparisons}
            amount_cmp = num_map["amount"]
            self.assertEqual(amount_cmp.baseline_mean, 20.0)
            self.assertEqual(amount_cmp.candidate_mean, 40.0)
            self.assertEqual(amount_cmp.mean_delta, 20.0)
            self.assertEqual(amount_cmp.mean_pct_change, 100.0)

            cat_map = {c.column: c for c in report.categorical_comparisons}
            reg_cmp = cat_map["region"]
            self.assertTrue(reg_cmp.mode_changed)
            self.assertEqual(reg_cmp.baseline_mode, "North")
            self.assertEqual(reg_cmp.candidate_mode, "South")
            self.assertEqual(reg_cmp.new_categories, ["West"])
            self.assertEqual(reg_cmp.dropped_categories, ["East", "North"])

            json_path = write_comparison_json(tmp / "compare.json", report)
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["comparison"]["row_delta"], 1)

            md = render_comparison_markdown(report)
            self.assertIn("# Dataset Comparison Report", md)
            self.assertIn("`legacy_code`", md)
            self.assertIn("`channel`", md)

            html_doc = render_comparison_html(report)
            self.assertIn("<!DOCTYPE html>", html_doc)
            self.assertIn("Numeric Distribution Shifts", html_doc)


if __name__ == "__main__":
    unittest.main()
