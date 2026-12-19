"""Phase 2 tests: leakage detection, missingness forensics, drift, and correlation."""

import numpy as np
import polars as pl

from doctor.correlation import analyze_correlations
from doctor.drift import check_temporal_drift
from doctor.leakage import detect_leakage
from doctor.missing import analyze_missingness


def test_leakage_detector_catches_injected_target_leak() -> None:
    rng = np.random.default_rng(42)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # Real signal depends moderately on x1
    probs = 1.0 / (1.0 + np.exp(-1.2 * x1))
    target = (rng.random(n) < probs).astype(int)

    # Deliberately inject a near-exact proxy leak (e.g. target_shifted / post-outcome code)
    leaked = target.copy()
    # Flip 1% to make it realistic yet unmistakably leaky
    leaked[:4] = 1 - leaked[:4]

    df = pl.DataFrame(
        {
            "x1": x1,
            "x2_noise": x2,
            "target_leaked": leaked,
            "target": target,
        }
    )

    result, findings = detect_leakage(df, target_column="target", task_type="classification")
    suspect_cols = [s["column"] for s in result["top_suspects"]]
    assert "target_leaked" in suspect_cols
    assert "x2_noise" not in suspect_cols
    assert any(f.check_type == "leakage" and f.column == "target_leaked" for f in findings)


def test_missingness_clusters_mnar_and_simulation() -> None:
    rng = np.random.default_rng(7)
    n = 300
    target = rng.integers(0, 2, size=n)
    # MNAR: col_a is mostly null when target == 1
    miss_mask = (target == 1) & (rng.random(n) < 0.7)
    col_a = [None if m else float(rng.normal()) for m in miss_mask]
    # Co-missing with col_a
    col_b = [None if m else float(rng.normal()) for m in miss_mask]
    col_c = rng.normal(size=n)

    df = pl.DataFrame({"a": col_a, "b": col_b, "c": col_c, "target": target})
    res, findings = analyze_missingness(df, target_column="target", task_type="classification")

    assert ["a", "b"] in res["clusters"]
    assert "a" in res["mnar_columns"]
    assert res["simulation"] is not None
    assert res["simulation"]["rows_lost_pct"] > 0.20
    check_types = {f.check_type for f in findings}
    assert "comissing_cluster" in check_types
    assert "mnar_hint" in check_types


def test_temporal_drift_flags_shifted_feature() -> None:
    rng = np.random.default_rng(99)
    n = 600
    dates = pl.date_range(
        start=pl.date(2025, 1, 1),
        end=pl.date(2025, 1, 1) + pl.duration(days=n - 1),
        eager=True,
    )
    # Early 80% ~ N(0, 1), Late 20% ~ N(5, 1) -> huge PSI
    drifted = np.concatenate([rng.normal(0, 1, 480), rng.normal(5, 1, 120)])
    stable = rng.normal(0, 1, n)

    df = pl.DataFrame({"dt": dates, "drifted_feat": drifted, "stable_feat": stable})
    res, findings = check_temporal_drift(df, date_column="dt")
    assert "drifted_feat" in res["drifting_features"]
    assert "stable_feat" not in res["drifting_features"]
    assert any(f.check_type == "temporal_drift" and f.column == "drifted_feat" for f in findings)


def test_correlation_mixed_types_clusters_and_vif() -> None:
    rng = np.random.default_rng(123)
    n = 200
    a = rng.normal(size=n)
    b = a * 2.0 + 1.0  # exact linear duplicate -> corr = 1.0, high VIF
    cat = ["high" if v > 0 else "low" for v in a]
    df = pl.DataFrame({"a": a, "b": b, "cat": cat})

    res, findings = analyze_correlations(df)
    assert len(res["clusters"]) == 1
    assert set(res["clusters"][0]["columns"]) == {"a", "b"}
    assert any(f.check_type == "redundant_features" for f in findings)
