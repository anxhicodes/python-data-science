"""End-to-end CLI tests for profile, clean, validate, and report commands."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from eda_toolkit.cli import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "examples" / "retail_orders_sample.csv"
SAMPLE_CONTRACT = PROJECT_ROOT / "examples" / "retail_orders_contract.json"


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_profile_and_clean_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            json_out = tmp / "profile.json"
            md_out = tmp / "summary.md"
            code, stdout, stderr = self._run_cli(
                [
                    "profile",
                    "--input",
                    str(SAMPLE_CSV),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ]
            )
            self.assertEqual(code, 0, stderr)
            self.assertIn("Dataset: retail_orders_sample.csv", stdout)
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())

            cleaned_csv = tmp / "cleaned.csv"
            c_code, c_out, c_err = self._run_cli(
                [
                    "clean",
                    "--input",
                    str(SAMPLE_CSV),
                    "--output",
                    str(cleaned_csv),
                    "--impute-numeric",
                    "median",
                    "--impute-categorical",
                    "mode",
                ]
            )
            self.assertEqual(c_code, 0, c_err)
            self.assertIn("duplicates removed: 1", c_out)
            self.assertTrue(cleaned_csv.exists())

    def test_validate_fails_on_dirty_input_and_passes_after_clean_report(self) -> None:
        code, stdout, _ = self._run_cli(
            ["validate", "--input", str(SAMPLE_CSV), "--rules", str(SAMPLE_CONTRACT)]
        )
        self.assertEqual(code, 1)
        self.assertIn("Quality Validation: FAILED", stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "eda_out"
            r_code, r_out, r_err = self._run_cli(
                [
                    "report",
                    "--input",
                    str(SAMPLE_CSV),
                    "--output-dir",
                    str(out_dir),
                    "--rules",
                    str(SAMPLE_CONTRACT),
                    "--clean",
                    "--impute-numeric",
                    "median",
                ]
            )
            self.assertEqual(r_code, 0, r_err)
            self.assertIn("Quality Validation: PASSED (9/9 checks)", r_out)
            self.assertTrue((out_dir / "eda_report.html").exists())
            self.assertTrue((out_dir / "summary.md").exists())
            self.assertTrue((out_dir / "cleaned_data.csv").exists())
            self.assertTrue((out_dir / "charts" / "correlation_heatmap.svg").exists())

            profile_data = json.loads((out_dir / "profile.json").read_text(encoding="utf-8"))
            self.assertTrue(profile_data["quality"]["passed"])
            self.assertEqual(profile_data["cleaning"]["duplicates_removed"], 1)


if __name__ == "__main__":
    unittest.main()
