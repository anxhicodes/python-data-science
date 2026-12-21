# Exploratory Data Analysis Toolkit (`01-exploratory-data-analysis-toolkit`)

A clean, modular, zero-dependency Python 3.10+ toolkit for **deterministic data cleaning**, **statistical profiling**, **automated data-quality assertions**, and **SVG/HTML/Markdown/JSON EDA reporting**.

Built as **Project #1 (Level 1 — Beginner Foundations)** in [`python-data-science`](../README.md).

---

## Features

- **CSV Ingestion & Type Inference**: Automatically detects `integer`, `float`, `boolean`, `date`, `categorical`, and `text` columns while recognizing standard null tokens (`NA`, `N/A`, `null`, `None`, `NaN`, empty strings).
- **Deterministic Data Cleaning**: Trims whitespace, coerces unparseable cells to null, removes exact duplicate rows, optionally drops overly sparse rows, imputes missing values (`mean`, `median`, `zero`, `mode`, `unknown`), and records a full cleaning audit log.
- **Statistical Profiling**: Computes count, missingness %, cardinality, mean, median, sample standard deviation, variance, Q1/Q3 quartiles, IQR, Fisher-Pearson skewness, Tukey fence outlier counts, categorical top-k frequencies, date spans, and pairwise **Pearson correlation matrices**.
- **Grouped Categorical Aggregations**: Segments numeric metrics (`count`, `total`, `mean`, `median`, `min`, `max`, `std_dev`) across categorical buckets with optional `--group-by` flags in `profile`/`report` or the dedicated `groupby` subcommand.
- **Multi-Dataset Comparison**: Compares baseline vs. candidate datasets for schema additions/removals/type changes, row & completeness deltas, numeric mean/median shifts, and categorical mode/cardinality drift via `compare`.
- **Automated Data-Quality Assertions**: Evaluates JSON contracts supporting `min_rows`, `no_duplicate_rows`, `not_null`, `unique`, `min_value`, `max_value`, `allowed_values`, `regex_match`, `max_missing_ratio`, and `dtype_is` with non-zero exit codes on contract failures.
- **Pure-Python Visualizations & Reports**: Generates standalone SVG histograms, horizontal category bar charts, correlation heatmaps, machine-readable `profile.json`, `summary.md`, and self-contained HTML5 dashboards (`eda_report.html`, `comparison.html`).

---

## Architecture

```text
01-exploratory-data-analysis-toolkit/
├── pyproject.toml
├── README.md
├── examples/
│   ├── retail_orders_sample.csv         # Sample dataset with whitespace, duplicates, nulls & outliers
│   └── retail_orders_contract.json      # Sample JSON data-quality contract
├── src/
│   └── eda_toolkit/
│       ├── __init__.py                  # Public API exports & package version
│       ├── __main__.py                  # `python3 -m eda_toolkit` entry point
│       ├── models.py                    # Typed domain models & ValidationError
│       ├── loader.py                    # CSV ingestion & dominant-type inference
│       ├── cleaner.py                   # CleaningConfig, transformations & CSV export
│       ├── profiler.py                  # Descriptive statistics, IQR outliers, correlations & groupby
│       ├── comparator.py                # Multi-dataset schema & distribution comparison engine
│       ├── quality.py                   # Data-quality contract loader & rule evaluator
│       ├── visualizer.py                # Pure-Python SVG histograms, bar charts & heatmaps
│       ├── reporter.py                  # JSON, Markdown & self-contained HTML exporters
│       └── cli.py                       # argparse CLI (`profile`, `groupby`, `clean`, `validate`, `compare`, `report`)
└── tests/
    ├── __init__.py
    ├── test_loader.py
    ├── test_cleaner.py
    ├── test_profiler.py
    ├── test_comparator.py
    ├── test_quality.py
    ├── test_visualizer_reporter.py
    └── test_cli.py
```

---

## Requirements

- Python **3.10+** (uses only the Python Standard Library).

---

## Quick Start

Run directly from `01-exploratory-data-analysis-toolkit/`:

```bash
PYTHONPATH=src python3 -m eda_toolkit --help
```

### 1. Profile a Dataset

```bash
PYTHONPATH=src python3 -m eda_toolkit profile \
  --input examples/retail_orders_sample.csv \
  --json-out /tmp/profile.json \
  --md-out /tmp/summary.md
```

### 2. Clean a Dataset

```bash
PYTHONPATH=src python3 -m eda_toolkit clean \
  --input examples/retail_orders_sample.csv \
  --output /tmp/cleaned_orders.csv \
  --impute-numeric median \
  --impute-categorical mode
```

### 3. Validate Against a Data-Quality Contract

```bash
PYTHONPATH=src python3 -m eda_toolkit validate \
  --input /tmp/cleaned_orders.csv \
  --rules examples/retail_orders_contract.json
```

### 4. Grouped Categorical Aggregations

```bash
PYTHONPATH=src python3 -m eda_toolkit groupby \
  --input examples/retail_orders_sample.csv \
  --by category \
  --metrics quantity,unit_price \
  --md-out /tmp/groupby.md
```

### 5. Compare Two Datasets (Baseline vs. Candidate)

```bash
PYTHONPATH=src python3 -m eda_toolkit compare \
  --baseline examples/retail_orders_sample.csv \
  --candidate /tmp/cleaned_orders.csv \
  --md-out /tmp/comparison.md \
  --html-out /tmp/comparison.html
```

### 6. Generate Full End-to-End EDA Report (HTML + SVG + JSON + Markdown)

```bash
PYTHONPATH=src python3 -m eda_toolkit report \
  --input examples/retail_orders_sample.csv \
  --output-dir /tmp/eda_output \
  --rules examples/retail_orders_contract.json \
  --clean \
  --impute-numeric median \
  --group-by category
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -t . -v
```
