"""Empirical data leakage detection via univariate CV probes (Phase 2.1)."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from doctor.report import Finding, Severity


def _encode_features(df: pl.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, list[int]]:
    """Convert Polars feature columns to a float64 numpy array + categorical indices."""
    arrays: list[np.ndarray] = []
    cat_indices: list[int] = []

    for idx, col in enumerate(feature_cols):
        s = df[col]
        if s.dtype.is_numeric() or s.dtype == pl.Boolean:
            arr = s.cast(pl.Float64).to_numpy()
        elif s.dtype in (pl.Date, pl.Datetime):
            arr = s.cast(pl.Int64).cast(pl.Float64).to_numpy()
        else:
            # Fast dictionary encoding for strings/categoricals; preserve nulls as -1
            codes = (
                s.cast(pl.String)
                .cast(pl.Categorical)
                .to_physical()
                .cast(pl.Float64)
                .fill_null(-1.0)
                .to_numpy()
            )
            arr = codes
            cat_indices.append(idx)
        arrays.append(arr)

    if not arrays:
        return np.empty((df.height, 0), dtype=np.float64), []
    return np.column_stack(arrays), cat_indices


def _encode_target(
    series: pl.Series, task_type: Literal["classification", "regression"]
) -> tuple[np.ndarray, int]:
    """Encode target series to numpy array; returns (y, n_classes)."""
    if task_type == "regression":
        return series.cast(pl.Float64).to_numpy(), 0

    if series.dtype.is_integer() or series.dtype == pl.Boolean:
        y_raw = series.cast(pl.Int64).to_numpy()
        _, y = np.unique(y_raw, return_inverse=True)
    else:
        vals = series.cast(pl.String).to_list()
        _, y = np.unique(vals, return_inverse=True)
    n_classes = len(np.unique(y))
    return y, n_classes


def _cv_score(
    X: np.ndarray,
    y: np.ndarray,
    task_type: Literal["classification", "regression"],
    n_classes: int,
    cat_indices: list[int] | None = None,
    n_splits: int = 5,
    n_estimators: int = 100,
    seed: int = 42,
) -> tuple[float, str]:
    """Run K-fold CV with LightGBM and return (oof_score, metric_name)."""
    n_samples = len(y)
    effective_splits = min(n_splits, n_samples)
    if task_type == "classification":
        _, counts = np.unique(y, return_counts=True)
        effective_splits = min(effective_splits, int(counts.min()))
        if effective_splits < 2:
            return 0.0, "auc"
        splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    else:
        if effective_splits < 2:
            return 0.0, "r2"
        splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)

    if task_type == "classification":
        oof = np.zeros((n_samples, n_classes), dtype=np.float64)
        for train_idx, val_idx in splitter.split(X, y):
            model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=max(5, min(20, len(train_idx) // 10)),
                random_state=seed,
                verbosity=-1,
                n_jobs=1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(
                    X[train_idx],
                    y[train_idx],
                    categorical_feature=cat_indices if cat_indices else "auto",
                )
            probs = model.predict_proba(X[val_idx])
            if probs.shape[1] == n_classes:
                oof[val_idx] = probs
            else:
                for i, cls in enumerate(model.classes_):
                    oof[val_idx, int(cls)] = probs[:, i]

        if n_classes == 2:
            return float(roc_auc_score(y, oof[:, 1])), "auc"
        try:
            return float(roc_auc_score(y, oof, multi_class="ovr", average="macro")), "auc_macro"
        except ValueError:
            preds = np.argmax(oof, axis=1)
            return float(f1_score(y, preds, average="macro")), "f1_macro"

    oof_reg = np.zeros(n_samples, dtype=np.float64)
    for train_idx, val_idx in splitter.split(X):
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=max(5, min(20, len(train_idx) // 10)),
            random_state=seed,
            verbosity=-1,
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                X[train_idx],
                y[train_idx],
                categorical_feature=cat_indices if cat_indices else "auto",
            )
        oof_reg[val_idx] = model.predict(X[val_idx])

    return float(r2_score(y, oof_reg)), "r2"


def detect_leakage(
    df: pl.DataFrame,
    target_column: str,
    task_type: Literal["classification", "regression"],
    date_column: str | None = None,
    max_rows: int = 100_000,
    epsilon: float = 0.01,
    hard_ceiling: float = 0.98,
    seed: int = 42,
) -> tuple[dict[str, Any], list[Finding]]:
    """Detect target leakage using baseline vs. single-feature LightGBM CV probes."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} not found.")

    clean_df = df.filter(pl.col(target_column).is_not_null())
    if clean_df.height > max_rows:
        clean_df = clean_df.sample(n=max_rows, seed=seed)

    feature_cols = [c for c in clean_df.columns if c != target_column]
    if not feature_cols or clean_df.height < 20:
        return {"baseline_score": None, "metric": None, "feature_scores": {}, "top_suspects": []}, []

    y, n_classes = _encode_target(clean_df[target_column], task_type)
    if task_type == "classification" and n_classes < 2:
        return {"baseline_score": None, "metric": "auc", "feature_scores": {}, "top_suspects": []}, []

    X_all, cat_indices = _encode_features(clean_df, feature_cols)
    baseline_score, metric_name = _cv_score(
        X_all, y, task_type, n_classes, cat_indices=cat_indices, n_estimators=100, seed=seed
    )

    feature_scores: dict[str, float] = {}
    suspects: list[dict[str, Any]] = []
    findings: list[Finding] = []

    for idx, col in enumerate(feature_cols):
        X_single = X_all[:, [idx]]
        single_cats = [0] if idx in cat_indices else []
        score, _ = _cv_score(
            X_single, y, task_type, n_classes, cat_indices=single_cats, n_estimators=200, seed=seed
        )
        feature_scores[col] = round(score, 4)

        min_meaningful = 0.55 if metric_name.startswith("auc") else 0.15
        near_baseline = baseline_score > min_meaningful and score >= (baseline_score - epsilon)
        above_ceiling = score >= hard_ceiling

        if near_baseline or above_ceiling:
            # Optional temporal heuristic: check correlation with date_column if available
            temporal_note = ""
            if date_column and date_column in clean_df.columns and col != date_column:
                temporal_note = (
                    f" Verify whether `{col}` is recorded after `{date_column}` "
                    "(post-outcome leakage pattern)."
                )

            reason = (
                f"exceeds ceiling ({score:.3f} >= {hard_ceiling:.2f})"
                if above_ceiling
                else f"matches full-model baseline ({score:.3f} vs {baseline_score:.3f})"
            )
            severity = Severity.BLOCKER if above_ceiling else Severity.DANGER
            suspects.append(
                {
                    "column": col,
                    "score": round(score, 4),
                    "baseline_score": round(baseline_score, 4),
                    "metric": metric_name,
                }
            )
            findings.append(
                Finding(
                    severity=severity,
                    title=f"Potential target leakage in '{col}' ({metric_name}={score:.3f})",
                    detail=(
                        f"Single-feature LightGBM CV score for `{col}` alone {reason}. "
                        f"One column explaining nearly the entire target is a classic leakage signature.{temporal_note}"
                    ),
                    evidence={
                        "single_feature_score": round(score, 4),
                        "baseline_score": round(baseline_score, 4),
                        "metric": metric_name,
                    },
                    suggested_fix_code=f"df = df.drop({col!r})",
                    check_type="leakage",
                    column=col,
                )
            )

    suspects.sort(key=lambda s: s["score"], reverse=True)
    return {
        "baseline_score": round(baseline_score, 4),
        "metric": metric_name,
        "feature_scores": feature_scores,
        "top_suspects": suspects,
    }, findings
