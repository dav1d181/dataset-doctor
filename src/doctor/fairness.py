"""Descriptive slice-level fairness and performance disparity analysis (Phase 3.1)."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

from doctor.leakage import _encode_features, _encode_target
from doctor.report import Finding, Severity


def _oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    task_type: Literal["classification", "regression"],
    n_classes: int,
    cat_indices: list[int],
    seed: int = 42,
) -> np.ndarray:
    """Compute OOF class predictions (classification) or numeric predictions (regression)."""
    n_samples = len(y)
    n_splits = min(5, n_samples)
    if task_type == "classification":
        _, counts = np.unique(y, return_counts=True)
        n_splits = min(n_splits, int(counts.min()))
        if n_splits < 2:
            return np.zeros(n_samples, dtype=np.int64)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(n_samples, dtype=np.int64)
        for tr, va in splitter.split(X, y):
            model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                min_child_samples=max(5, min(20, len(tr) // 10)),
                random_state=seed,
                verbosity=-1,
                n_jobs=1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(
                    X[tr], y[tr], categorical_feature=cat_indices if cat_indices else "auto"
                )
            oof[va] = model.predict(X[va])
        return oof

    if n_splits < 2:
        return np.zeros(n_samples, dtype=np.float64)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_reg = np.zeros(n_samples, dtype=np.float64)
    for tr, va in splitter.split(X):
        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            min_child_samples=max(5, min(20, len(tr) // 10)),
            random_state=seed,
            verbosity=-1,
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                X[tr], y[tr], categorical_feature=cat_indices if cat_indices else "auto"
            )
        oof_reg[va] = model.predict(X[va])
    return oof_reg


def analyze_slices(
    df: pl.DataFrame,
    target_column: str,
    task_type: Literal["classification", "regression"] = "classification",
    sensitive_columns: list[str] | None = None,
    disparity_threshold: float = 0.10,
    max_rows: int = 50_000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[Finding]]:
    """Compute per-slice model metrics across categorical and quantile-bucketed numeric columns."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} not found.")

    clean_df = df.filter(pl.col(target_column).is_not_null())
    if clean_df.height < 30:
        return {"overall": {}, "slices": {}}, []
    if clean_df.height > max_rows:
        clean_df = clean_df.sample(n=max_rows, seed=seed)

    feature_cols = [c for c in clean_df.columns if c != target_column]
    if not feature_cols:
        return {"overall": {}, "slices": {}}, []

    y, n_classes = _encode_target(clean_df[target_column], task_type)
    if task_type == "classification" and n_classes < 2:
        return {"overall": {}, "slices": {}}, []

    X, cat_indices = _encode_features(clean_df, feature_cols)
    preds = _oof_predictions(X, y, task_type, n_classes, cat_indices, seed=seed)

    if task_type == "classification":
        overall_score = float(accuracy_score(y, preds))
        metric_name = "accuracy"
    else:
        overall_score = float(r2_score(y, preds))
        metric_name = "r2"

    # Determine which columns to slice
    candidate_cols = sensitive_columns if sensitive_columns else feature_cols
    candidate_cols = [c for c in candidate_cols if c in clean_df.columns and c != target_column]

    slice_results: dict[str, list[dict[str, Any]]] = {}
    findings: list[Finding] = []

    for col in candidate_cols:
        s = clean_df[col]
        if s.dtype.is_numeric():
            if s.drop_nulls().n_unique() < 4:
                groups = s.cast(pl.String).fill_null("__NULL__").to_numpy()
            else:
                try:
                    groups = (
                        s.qcut(4, allow_duplicates=True)
                        .cast(pl.String)
                        .fill_null("__NULL__")
                        .to_numpy()
                    )
                except (pl.exceptions.PolarsError, ValueError):
                    continue
        elif s.dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Boolean):
            n_uniq = s.drop_nulls().n_unique()
            if n_uniq < 2 or n_uniq > 20:
                continue
            groups = s.cast(pl.String).fill_null("__NULL__").to_numpy()
        else:
            continue

        col_slices: list[dict[str, Any]] = []
        for g_val in np.unique(groups):
            mask = groups == g_val
            n_slice = int(np.sum(mask))
            if n_slice < 10:
                continue
            y_s = y[mask]
            p_s = preds[mask]
            if task_type == "classification":
                score = float(accuracy_score(y_s, p_s))
                f1 = float(f1_score(y_s, p_s, average="macro", zero_division=0))
                cm = confusion_matrix(y_s, p_s).tolist()
                col_slices.append(
                    {
                        "slice": str(g_val),
                        "n": n_slice,
                        "accuracy": round(score, 4),
                        "f1_macro": round(f1, 4),
                        "confusion_matrix": cm,
                    }
                )
            else:
                score = float(r2_score(y_s, p_s)) if len(np.unique(y_s)) > 1 else 0.0
                mae = float(mean_absolute_error(y_s, p_s))
                col_slices.append(
                    {
                        "slice": str(g_val),
                        "n": n_slice,
                        "r2": round(score, 4),
                        "mae": round(mae, 4),
                    }
                )

        if len(col_slices) >= 2:
            slice_results[col] = col_slices
            scores = [item[metric_name] for item in col_slices]
            min_s, max_s = min(scores), max(scores)
            worst = min(col_slices, key=lambda item: item[metric_name])
            drop = overall_score - worst[metric_name]

            if drop >= disparity_threshold:
                is_sensitive = sensitive_columns is not None and col in sensitive_columns
                sev = Severity.DANGER if is_sensitive else Severity.WARNING
                findings.append(
                    Finding(
                        severity=sev,
                        title=(
                            f"Slice performance disparity in '{col}' "
                            f"({metric_name} {min_s:.0%}–{max_s:.0%})"
                        ),
                        detail=(
                            f"{metric_name} across `{col}` slices ranges from {min_s:.1%} to {max_s:.1%} "
                            f"(overall {overall_score:.1%}). Worst slice `{worst['slice']}` "
                            f"(n={worst['n']:,}) is {drop:.1%} below the overall mean."
                        ),
                        evidence={
                            "overall": round(overall_score, 4),
                            "worst_slice": worst,
                            "min": min_s,
                            "max": max_s,
                        },
                        check_type="slice_disparity",
                        column=col,
                    )
                )

    return {
        "overall": {"metric": metric_name, "score": round(overall_score, 4)},
        "slices": slice_results,
    }, findings
