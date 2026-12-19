# Dataset Doctor

**Catch target leakage, informative missingness, drift, and slice disparities before you train.**

> **Live Demo:** https://dataset-doctor-kzyef3fh83juvo6n7f6dhj.streamlit.app/ (click **Load Demo Dataset** to try it in 1 click)

<!-- Record a 20-30s demo GIF and save it to docs/demo.gif -->
<!-- ![Dataset Doctor Demo](docs/demo.gif) -->

## What It Catches

- **Empirical Target Leakage (Univariate CV Probes):** Trains a 5-fold LightGBM baseline and probes every feature independently. Catches post-outcome columns (e.g. `cancellation_reason_code`, `discharge_status`) that explain the target on their own—even when correlated features hide them in feature-importance rankings.
- **Missingness Forensics:** Clusters co-missing columns, detects MNAR signals (where missingness correlates with the target), and simulates `drop_nulls()` vs. imputation deltas.
- **Temporal & Train/Prod Drift:** Splits by time (80/20) or compares two datasets (`doctor compare train.csv prod.csv`) using PSI and KL divergence.
- **Mixed-Type Multicollinearity:** Unified association matrix (Spearman + correlation ratio + Cramér's V), near-duplicate feature clusters, and numeric VIF.
- **Slice & Fairness Diagnostics:** Reports accuracy/F1/R²/MAE spreads across categoricals and numeric quantile buckets, flagging degraded slices with worst-slice confusion matrices.
- **Statistical Hygiene:** Exact/near duplicates, numeric/boolean values stored as strings (`"$1,200.50"`), whitespace/case variants (`"NY"` vs `" ny "`), constant columns, and 100%-unique ID columns.

## Quickstart

### Install

```bash
pip install dataset-doctor
```

Or from source for local development (includes Streamlit UI, FastAPI backend, and test tools):

```bash
git clone https://github.com/dav1d181/dataset-doctor.git
cd dataset-doctor
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[all]"
```

### Python SDK

```python
from doctor import audit, compare

report = audit("tests/fixtures/demo_churn.csv", target="churned", date_column="signup_date")
print(report.to_markdown())
report.export_pdf("report.pdf")

# Train vs. production drift
drift_report = compare("train.csv", "prod.csv", target="churned")
```

### CLI

```bash
doctor audit tests/fixtures/demo_churn.csv --target churned --date-col signup_date --fail-on danger
doctor compare train.csv prod.csv --target churned --fail-on warning
```

### Streamlit Web UI

```bash
streamlit run app/streamlit_app.py
```

Click **Load Demo Dataset** to inspect the bundled messy churn dataset immediately.

## CI / GitHub Actions

Fail pull requests automatically if a dataset introduces leakage or critical hygiene issues:

```yaml
# .github/workflows/dataset-doctor.yml
name: Dataset Doctor Audit
on: [pull_request]

jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install dataset-doctor
      - run: doctor audit data/train.csv --target target --fail-on danger
```

## Architecture

- `src/doctor/` — Pure Python analysis engine with zero UI dependencies. Every module emits typed, serializable Pydantic `Finding` and `Report` objects.
- `app/streamlit_app.py` — Streamlit UI calling `doctor.audit()`.
- `src/doctor/api.py` — FastAPI backend (`POST /reports`, `GET /reports/{id}`, `/markdown`, `/og.svg`) backed by SQLite.
