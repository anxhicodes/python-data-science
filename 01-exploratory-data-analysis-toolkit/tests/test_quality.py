"""Unit tests for automated data-quality assertions and JSON contracts."""

import json
from pathlib import Path
import tempfile
import unittest

from eda_toolkit.loader import load_csv
from eda_toolkit.models import QualityRule, ValidationError
from eda_toolkit.quality import load_rules_from_json, validate_table


class TestQuality(unittest.TestCase):
    def test_validate_table_all_rule_types_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "orders.csv"
            csv_path.write_text(
                "order_id,region,price\n"
                "ORD-1,North,10.0\n"
                "ORD-2,South,25.0\n"
                "ORD-2,West,-5.0\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)

            rules = [
                QualityRule("min_rows", params={"min": 3}),
                QualityRule("no_duplicate_rows"),
                QualityRule("not_null", column="order_id"),
                QualityRule("unique", column="order_id"),
                QualityRule("regex_match", column="order_id", params={"pattern": r"^ORD-\d+$"}),
                QualityRule("allowed_values", column="region", params={"values": ["North", "South"]}),
                QualityRule("min_value", column="price", params={"min": 0}),
                QualityRule("max_value", column="price", params={"max": 100}),
                QualityRule("max_missing_ratio", column="price", params={"max_ratio": 0.1}),
                QualityRule("dtype_is", column="price", params={"dtype": "float"}),
            ]
            report = validate_table(table, rules)
            self.assertEqual(report.total_checks, 10)
            self.assertFalse(report.passed)
            self.assertEqual(report.passed_checks, 7)
            self.assertEqual(report.failed_checks, 3)

    def test_load_rules_from_json_and_invalid_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            contract = Path(tmpdir) / "rules.json"
            contract.write_text(
                json.dumps({"rules": [{"rule_type": "min_rows", "params": {"min": 2}}]}),
                encoding="utf-8",
            )
            loaded = load_rules_from_json(contract)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].rule_type, "min_rows")

            bad_contract = Path(tmpdir) / "bad.json"
            bad_contract.write_text(json.dumps({"rules": [{"rule_type": "unknown_rule"}]}), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_rules_from_json(bad_contract)


if __name__ == "__main__":
    unittest.main()
