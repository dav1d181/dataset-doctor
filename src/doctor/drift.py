"""Temporal drift detection (Phase 2.3) and train-vs-prod dataset comparison (Phase 4.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from doctor.report import Finding, Severity

_EPS = 1e-6


def _psi_and_kl_numeric(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Compute Population Stability Index (PSI) and KL divergence for numeric arrays."""
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 5 or len(actual) < 5:
        return 0.0, 0.0

    effective_bins = min(n_bins, max(3, len(actual) // 20))
    quantiles = np.linspace(0, 100, effective_bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 2:
        return 0.0, 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(expected)), _EPS, None)
    act_pct = np.clip(act_counts / max(1, len(actual)), _EPS, None)

    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    kl = float(np.sum(act_pct * np.log(act_pct / exp_pct)))
    return psi, kl


def _psi_and_kl_categorical(expected: pl.Series, actual: pl.Series) -> tuple[float, float]:
    """Compute PSI and KL divergence for categorical/string series."""
    exp_s = expected.cast(pl.String).fill_null("__NULL__")
    act_s = actual.cast(pl.String).fill_null("__NULL__")
    if exp_s.len() == 0 or act_s.len() == 0:
        return 0.0, 0.0

    exp_vc = {r[0]: r[1] for r in exp_s.value_counts().iter_rows()}
    act_vc = {r[0]: r[1] for r in act_s.value_counts().iter_rows()}
    cats = sorted(set(exp_vc) | set(act_vc))

    exp_arr = np.array([exp_vc.get(c, 0) / exp_s.len() for c in cats], dtype=np.float64)
    act_arr = np.array([act_vc.get(c, 0) / act_s.len() for c in cats], dtype=np.float64)

    exp_arr = np.clip(exp_arr, _EPS, None)
    act_arr = np.clip(act_arr, _EPS, None)
    exp_arr = exp_arr / exp_arr.sum()
    act_arr = act_arr / act_arr.sum()

    psi = float(np.sum((act_arr - exp_arr) * np.log(act_arr / exp_arr)))
    kl = float(np.sum(act_arr * np.log(act_arr / exp_arr)))
    return psi, kl


def check_temporal_drift(
    df: pl.DataFrame,
    date_column: str,
    psi_threshold: float = 0.25,
) -> tuple[dict[str, Any], list[Finding]]:
    """Sort by date_column, split at 80th percentile, and compute PSI per feature."""
    if date_column not in df.columns:
        raise ValueError(f"Date column {date_column!r} not found.")

    ordered = df.filter(pl.col(date_column).is_not_null()).sort(date_column)
    if ordered.height < 20:
        return {"date_column": date_column, "feature_psi": {}, "drifting_features": []}, []

    split_idx = int(ordered.height * 0.80)
    early = ordered.head(split_idx)
    late = ordered.tail(ordered.height - split_idx)

    feature_psi: dict[str, float] = {}
    drifting: list[str] = []
    findings: list[Finding] = []

    for col in ordered.columns:
        if col == date_column:
            continue
        s_early = early[col]
        s_late = late[col]
        if s_early.dtype.is_numeric():
            psi, _ = _psi_and_kl_numeric(
                s_early.cast(pl.Float64).to_numpy(),
                s_late.cast(pl.Float64).to_numpy(),
            )
        elif s_early.dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Boolean):
            psi, _ = _psi_and_kl_categorical(s_early, s_late)
        else:
            continue

        feature_psi[col] = round(psi, 4)
        if psi > psi_threshold:
            drifting.append(col)
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"Temporal distribution drift in '{col}' (PSI={psi:.2f})",
                    detail=(
                        f"`{col}` shifted significantly between the earliest 80% and latest 20% "
                        f"of `{date_column}` (PSI={psi:.2f} > {psi_threshold}). "
                        "Use a time-based train/test split instead of random CV."
                    ),
                    evidence={"psi": round(psi, 4), "threshold": psi_threshold},
                    check_type="temporal_drift",
                    column=col,
                )
            )

    return {
        "date_column": date_column,
        "feature_psi": feature_psi,
        "drifting_features": drifting,
    }, findings


def compare_datasets(
    train_df: pl.DataFrame,
    prod_df: pl.DataFrame,
    target_column: str | None = None,
    psi_threshold: float = 0.25,
) -> tuple[dict[str, Any], list[Finding]]:
    """Compare baseline (train) vs current (prod) datasets for feature & target drift."""
    shared_cols = [c for c in train_df.columns if c in prod_df.columns]
    metrics: dict[str, dict[str, float]] = {}
    drifting: list[str] = []
    findings: list[Finding] = []

    for col in shared_cols:
        s_tr = train_df[col]
        s_pr = prod_df[col]
        if s_tr.dtype.is_numeric() and s_pr.dtype.is_numeric():
            psi, kl = _psi_and_kl_numeric(
                s_tr.cast(pl.Float64).to_numpy(),
                s_pr.cast(pl.Float64).to_numpy(),
            )
        else:
            psi, kl = _psi_and_kl_categorical(s_tr, s_pr)

        metrics[col] = {"psi": round(psi, 4), "kl_divergence": round(kl, 4)}
        if psi > psi_threshold:
            drifting.append(col)
            is_target = col == target_column
            sev = Severity.DANGER if is_target else Severity.WARNING
            label = "Target distribution shift" if is_target else "Feature drift"
            findings.append(
                Finding(
                    severity=sev,
                    title=f"{label} detected in '{col}' (PSI={psi:.2f})",
                    detail=(
                        f"`{col}` shifted between reference and comparison datasets "
                        f"(PSI={psi:.2f}, KL={kl:.3f})."
                    ),
                    evidence={"psi": round(psi, 4), "kl_divergence": round(kl, 4)},
                    check_type="dataset_drift",
                    column=col,
                )
            )

    return {"features": metrics, "drifting_features": drifting}, findings
