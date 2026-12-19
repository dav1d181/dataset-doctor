"""Phase 3 tests: fairness slices, fix-snippet library execution, and report diffing."""

import datetime as dt

import numpy as np
import polars as pl

from doctor.diff import diff_reports
from doctor.fairness import analyze_slices
from doctor.fixes import FIX_REGISTRY
from doctor.report import Finding, Report, Severity


def test_fairness_slice_disparity_detection() -> None:
    rng = np.random.default_rng(10)
    n = 400
    region = np.array(["north"] * 200 + ["south"] * 200)
    x = rng.normal(size=n)
    # In 'north', y is deterministic from x; in 'south', y is pure random noise
    y = np.where(region == "north", (x > 0).astype(int), rng.integers(0, 2, size=n))

    df = pl.DataFrame({"region": region, "x": x, "target": y})
    res, findings = analyze_slices(
        df,
        target_column="target",
        task_type="classification",
        sensitive_columns=["region"],
        disparity_threshold=0.10,
    )
    assert "region" in res["slices"]
    assert any(f.check_type == "slice_disparity" and f.column == "region" for f in findings)


def test_all_fix_snippets_execute_cleanly() -> None:
    df = pl.DataFrame(
        {
            "state": ["NY", " ny ", "NY", " ny "],
            "price": ["$1,000.00", "$250.50", "$1,000.00", None],
            "score": [1.0, 50.0, 1.0, 100.0],
            "dt": [
                dt.date(2025, 1, 1),
                dt.date(2025, 1, 2),
                dt.date(2025, 1, 1),
                dt.date(2025, 1, 4),
            ],
            "drop_me": [1, 2, 1, 3],
        }
    )

    deduped = FIX_REGISTRY["drop_duplicates"](df)
    assert deduped.height == 3

    normed = FIX_REGISTRY["strip_lowercase"](deduped, "state")
    assert normed["state"].n_unique() == 1

    flagged = FIX_REGISTRY["encode_is_missing"](normed, "price")
    assert "price_is_missing" in flagged.columns
    assert flagged["price_is_missing"].sum() == 1

    parsed = FIX_REGISTRY["parse_numeric_string"](flagged, "price")
    assert parsed["price"].dtype == pl.Float64

    dt_feat = FIX_REGISTRY["extract_datetime_features"](parsed, "dt")
    assert "dt_year" in dt_feat.columns

    wins = FIX_REGISTRY["winsorize"](dt_feat, "score", 0.1, 0.9)
    assert wins["score"].max() <= 100.0

    dropped = FIX_REGISTRY["drop_columns"](wins, ["drop_me"])
    assert "drop_me" not in dropped.columns


def test_report_diffing_resolved_new_persisting() -> None:
    f_dup = Finding(
        severity=Severity.WARNING, title="Dup", detail="d", check_type="exact_duplicates"
    )
    f_leak = Finding(
        severity=Severity.BLOCKER,
        title="Leak",
        detail="d",
        check_type="leakage",
        column="bad_col",
    )
    f_new = Finding(
        severity=Severity.INFO,
        title="New note",
        detail="d",
        check_type="semantic_type",
        column="email",
    )

    r1 = Report(dataset_name="v1.csv", findings=[f_dup, f_leak])
    r2 = Report(dataset_name="v2.csv", findings=[f_dup, f_new])

    diff = diff_reports(r1, r2)
    assert len(diff.resolved) == 1
    assert diff.resolved[0].column == "bad_col"
    assert len(diff.new) == 1
    assert diff.new[0].column == "email"
    assert len(diff.persisting) == 1
    assert "Resolved" in diff.to_markdown()
