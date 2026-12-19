"""Target column analysis and class imbalance / distribution diagnostics (Phase 1.3)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import polars as pl
from scipy import stats

from doctor.report import Finding, Severity


def analyze_target(
    df: pl.DataFrame,
    target_column: str,
    task_type: Literal["classification", "regression"],
) -> tuple[dict[str, Any], list[Finding]]:
    """Analyze the target column for imbalance, nulls, skewness, and heavy tails."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} not found in dataframe.")

    findings: list[Finding] = []
    series = df[target_column]
    null_count = int(series.null_count())
    if null_count > 0:
        findings.append(
            Finding(
                severity=Severity.BLOCKER,
                title=f"Target column '{target_column}' contains {null_count:,} nulls",
                detail=(
                    f"{null_count:,} rows ({null_count / max(1, df.height):.1%}) have missing "
                    f"target values and cannot be used for supervised training."
                ),
                evidence={"null_count": null_count, "n_rows": df.height},
                suggested_fix_code=f"df = df.filter(pl.col({target_column!r}).is_not_null())",
                check_type="target_nulls",
                column=target_column,
            )
        )

    clean = series.drop_nulls()
    if clean.len() == 0:
        return {"task_type": task_type, "null_count": null_count}, findings

    if task_type == "classification":
        vc = clean.value_counts(sort=True)
        total = clean.len()
        classes = [
            {
                "label": str(row[target_column]),
                "count": int(row["count"]),
                "ratio": round(int(row["count"]) / total, 4),
            }
            for row in vc.iter_rows(named=True)
        ]
        maj_count = classes[0]["count"]
        min_count = classes[-1]["count"]
        imbalance_ratio = round(maj_count / max(1, min_count), 2)

        if len(classes) < 2:
            findings.append(
                Finding(
                    severity=Severity.BLOCKER,
                    title=f"Target '{target_column}' has only 1 class",
                    detail="Cannot train a classifier on a single unique class.",
                    evidence={"classes": classes},
                    check_type="target_single_class",
                    column=target_column,
                )
            )
        elif imbalance_ratio > 10.0:
            sev = Severity.DANGER if imbalance_ratio > 50.0 else Severity.WARNING
            findings.append(
                Finding(
                    severity=sev,
                    title=f"Severe class imbalance in '{target_column}' ({imbalance_ratio}:1)",
                    detail=(
                        f"Majority class `{classes[0]['label']}` has {maj_count:,} rows vs "
                        f"minority `{classes[-1]['label']}` with {min_count:,} rows. "
                        "Consider class weights or resampling; report per-class metrics, never plain accuracy."
                    ),
                    evidence={"imbalance_ratio": imbalance_ratio, "classes": classes},
                    suggested_fix_code=(
                        "model = lgb.LGBMClassifier(class_weight='balanced', random_state=42)"
                    ),
                    check_type="target_imbalance",
                    column=target_column,
                )
            )

        return {
            "task_type": "classification",
            "n_classes": len(classes),
            "imbalance_ratio": imbalance_ratio,
            "classes": classes,
            "null_count": null_count,
        }, findings

    # Regression
    vals = clean.cast(pl.Float64).to_numpy()
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"task_type": "regression", "null_count": null_count}, findings

    counts, bin_edges = np.histogram(vals, bins=min(20, max(5, len(np.unique(vals)))))
    skewness = float(stats.skew(vals)) if len(vals) > 2 else 0.0
    kurtosis = float(stats.kurtosis(vals)) if len(vals) > 3 else 0.0
    zero_count = int(np.sum(vals == 0))
    neg_count = int(np.sum(vals < 0))

    if abs(skewness) > 1.5:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                title=f"Highly skewed regression target '{target_column}' (skew={skewness:.2f})",
                detail=(
                    f"`{target_column}` has skewness {skewness:.2f}. "
                    "Consider log1p / Box-Cox transformation or quantile loss."
                ),
                evidence={"skewness": round(skewness, 4), "kurtosis": round(kurtosis, 4)},
                suggested_fix_code=(
                    f"df = df.with_columns(pl.col({target_column!r}).log1p().alias('{target_column}_log'))"
                ),
                check_type="target_skew",
                column=target_column,
            )
        )

    if kurtosis > 5.0:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                title=f"Heavy-tailed target '{target_column}' (excess kurtosis={kurtosis:.2f})",
                detail=(
                    f"`{target_column}` exhibits heavy tails (excess kurtosis {kurtosis:.2f}). "
                    "MSE-based models may be dominated by outliers; consider Huber loss or winsorization."
                ),
                evidence={"kurtosis": round(kurtosis, 4)},
                check_type="target_heavy_tail",
                column=target_column,
            )
        )

    if neg_count > 0:
        findings.append(
            Finding(
                severity=Severity.INFO,
                title=f"Target '{target_column}' contains {neg_count:,} negative values",
                detail=(
                    f"Verify whether negative values are valid for `{target_column}` "
                    "(e.g., if it represents a strictly positive quantity like price or duration)."
                ),
                evidence={"negative_count": neg_count, "zero_count": zero_count},
                check_type="target_negatives",
                column=target_column,
            )
        )

    return {
        "task_type": "regression",
        "null_count": null_count,
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "zero_count": zero_count,
        "negative_count": neg_count,
        "histogram": {
            "counts": [int(c) for c in counts],
            "bin_edges": [round(float(e), 4) for e in bin_edges],
        },
    }, findings
