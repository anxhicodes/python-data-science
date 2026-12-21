"""Unit tests for SVG chart rendering and JSON/Markdown/HTML reporting."""

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from eda_toolkit.loader import load_csv
from eda_toolkit.profiler import aggregate_by_group, profile_dataset
from eda_toolkit.reporter import (
    render_html_report,
    render_markdown_report,
    write_json_report,
)
from eda_toolkit.visualizer import (
    render_bar_chart_svg,
    render_correlation_heatmap_svg,
    render_histogram_svg,
)


class TestVisualizerAndReporter(unittest.TestCase):
    def test_svg_charts_are_valid_xml(self) -> None:
        hist = render_histogram_svg("Price <USD>", [10.0, 20.0, 20.0, 35.0, 50.0])
        bar = render_bar_chart_svg("Region & Area", [("North", 5), ("South", 3)])
        heat = render_correlation_heatmap_svg(["a", "b"], [[1.0, -0.5], [-0.5, 1.0]])

        for svg in (hist, bar, heat):
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))

    def test_json_markdown_and_html_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "data.csv"
            csv_path.write_text(
                "cat,val_a,val_b\nA,10,20\nB,15,30\nA,25,50\n",
                encoding="utf-8",
            )
            table = load_csv(csv_path)
            profile = profile_dataset(table)
            grouped = [aggregate_by_group(table, "cat")]

            json_out = Path(tmpdir) / "profile.json"
            write_json_report(json_out, profile, grouped_reports=grouped)
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["profile"]["row_count"], 3)
            self.assertEqual(len(parsed["grouped_aggregations"]), 1)

            md = render_markdown_report(profile, grouped_reports=grouped)
            self.assertIn("# Exploratory Data Analysis Report", md)
            self.assertIn("`val_a`", md)
            self.assertIn("## Grouped Aggregation — `cat`", md)

            html_doc = render_html_report(table, profile, grouped_reports=grouped)
            self.assertIn("<!DOCTYPE html>", html_doc)
            self.assertIn("<svg", html_doc)
            self.assertIn("Pearson Correlation Matrix", html_doc)
            self.assertIn("Grouped Aggregation", html_doc)


if __name__ == "__main__":
    unittest.main()
