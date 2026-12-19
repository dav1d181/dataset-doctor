"""Missingness forensics: co-missingness clustering, MNAR hints, and drop vs impute (Phase 2.2)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import polars as pl
from scipy import stats

from doctor.leakage import _cv_score, _encode_features, _encode_target
from doctor.report import Finding, Severity


def _find_missingness_clusters(df: pl.DataFrame, cols_with_nulls: list[str]) -> list[list[str]]:
    """Cluster columns whose null indicators correlate >= 0.5."""
    if len(cols_with_nulls) < 2:
        return []

    mat = np.column_stack(
        [df[c].is_null().cast(pl.Int8).to_numpy() for c in cols_with_nulls]
    )
    # Guard against zero-variance columns
    stds = mat.std(axis=0)
    valid_idx = [i for i, s in enumerate(stds) if s > 0]
    if len(valid_idx) < 2:
        return []

    valid_cols = [cols_with_nulls[i] for i in valid_idx]
    corr = np.corrcoef(mat[:, valid_idx], rowvar=False)

    n = len(valid_cols)
    visited = [False] * n
    clusters: list[list[str]] = []

    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp: list[str] = []
        visited[i] = True
        while stack:
            curr = stack.pop()
            comp.append(valid_cols[curr])
            for j in range(n):
                if not visited[j] and abs(corr[curr, j]) >= 0.5:
                    visited[j] = True
                    stack.append(j)
        if len(comp) >= 2:
            clusters.append(sorted(comp))

    return clusters


def analyze_missingness(
    df: pl.DataFrame,
    target_column: str | None = None,
    task_type: Literal["classification", "regression"] | None = None,
    full_lazy: pl.LazyFrame | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Analyze missingness patterns, co-missingness clusters, MNAR hints, and drop vs impute."""
    findings: list[Finding] = []
    n_rows = df.height
    if n_rows == 0:
        return {"null_rates": {}, "clusters": [], "mnar_columns": []}, findings

    # Exact null rates on full lazy frame when available
    if full_lazy is not None:
        full_rows = int(full_lazy.select(pl.len()).collect().item()) or 1
        null_row = full_lazy.null_count().collect().row(0, named=True)
        null_rates = {k: round(int(v) / full_rows, 4) for k, v in null_row.items()}
    else:
        null_rates = {c: round(int(df[c].null_count()) / n_rows, 4) for c in df.columns}

    cols_with_nulls = [c for c, r in null_rates.items() if 0.0 < r < 1.0 and c != target_column]
    clusters = _find_missingness_clusters(df, cols_with_nulls)

    for cluster in clusters:
        findings.append(
            Finding(
                severity=Severity.INFO,
                title=f"Co-missingness cluster detected ({len(cluster)} columns)",
                detail=(
                    f"Records missing values in {', '.join(f'`{c}`' for c in cluster)} "
                    "tend to go missing together, suggesting a shared upstream cause."
                ),
                evidence={"columns": cluster},
                check_type="comissing_cluster",
            )
        )

    mnar_columns: list[str] = []
    if target_column and target_column in df.columns and cols_with_nulls:
        clean_target_df = df.filter(pl.col(target_column).is_not_null())
        for col in cols_with_nulls:
            is_null = clean_target_df[col].is_null()
            n_null = int(is_null.sum())
            n_present = clean_target_df.height - n_null
            if n_null < 10 or n_present < 10:
                continue

            t_null = clean_target_df.filter(is_null)[target_column]
            t_pres = clean_target_df.filter(~is_null)[target_column]

            p_val = 1.0
            if clean_target_df[target_column].dtype.is_numeric():
                _, p_val = stats.mannwhitneyu(
                    t_null.cast(pl.Float64).to_numpy(),
                    t_pres.cast(pl.Float64).to_numpy(),
                    alternative="two-sided",
                )
            else:
                # Contingency table on target categories
                cats = clean_target_df[target_column].cast(pl.String).unique().to_list()
                if len(cats) >= 2:
                    null_counts = [int((t_null.cast(pl.String) == c).sum()) for c in cats]
                    pres_counts = [int((t_pres.cast(pl.String) == c).sum()) for c in cats]
                    table = np.array([null_counts, pres_counts])
                    if table.sum() > 0 and np.all(table.sum(axis=0) > 0):
                        _, p_val, _, _ = stats.chi2_contingency(table)

            if p_val < 0.01:
                mnar_columns.append(col)
                findings.append(
                    Finding(
                        severity=Severity.WARNING,
                        title=f"Informative missingness (MNAR hint) in '{col}'",
                        detail=(
                            f"Target `{target_column}` differs significantly when `{col}` is null "
                            f"(p={p_val:.2e}). Add an `is_missing` indicator before imputing."
                        ),
                        evidence={"p_value": float(p_val), "null_rate": null_rates[col]},
                        suggested_fix_code=(
                            f"df = df.with_columns(\n"
                            f"    pl.col({col!r}).is_null().cast(pl.Int8).alias('{col}_is_missing')\n"
                            f")"
                        ),
                        check_type="mnar_hint",
                        column=col,
                    )
                )

    # Simulate drop rows vs median/mode impute when target and task_type are known
    simulation: dict[str, Any] | None = None
    if target_column and task_type and cols_with_nulls and df.height >= 40:
        clean_df = df.filter(pl.col(target_column).is_not_null())
        if clean_df.height > 20_000:
            clean_df = clean_df.sample(n=20_000, seed=42)
        feature_cols = [c for c in clean_df.columns if c != target_column]
        dropped_df = clean_df.drop_nulls()
        rows_lost_pct = 1.0 - (dropped_df.height / max(1, clean_df.height))

        # Imputed frame: median for numeric, "__MISSING__" for strings
        impute_exprs: list[pl.Expr] = []
        for c in feature_cols:
            if clean_df[c].dtype.is_numeric():
                med = clean_df[c].median()
                fill_val = float(med) if med is not None else 0.0
                impute_exprs.append(pl.col(c).fill_null(fill_val))
            elif clean_df[c].dtype in (pl.String, pl.Utf8, pl.Categorical):
                impute_exprs.append(pl.col(c).cast(pl.String).fill_null("__MISSING__"))
        imputed_df = clean_df.with_columns(impute_exprs) if impute_exprs else clean_df

        y_imp, n_classes_imp = _encode_target(imputed_df[target_column], task_type)
        if task_type == "regression" or n_classes_imp >= 2:
            X_imp, cats_imp = _encode_features(imputed_df, feature_cols)
            imp_score, metric = _cv_score(
                X_imp, y_imp, task_type, n_classes_imp, cat_indices=cats_imp, n_estimators=50
            )
            drop_score: float | None = None
            if dropped_df.height >= 20:
                y_drop, n_classes_drop = _encode_target(dropped_df[target_column], task_type)
                if task_type == "regression" or n_classes_drop >= 2:
                    X_drop, cats_drop = _encode_features(dropped_df, feature_cols)
                    drop_score, _ = _cv_score(
                        X_drop,
                        y_drop,
                        task_type,
                        n_classes_drop,
                        cat_indices=cats_drop,
                        n_estimators=50,
                    )

            simulation = {
                "rows_lost_pct": round(rows_lost_pct, 4),
                "impute_score": round(imp_score, 4),
                "drop_score": round(drop_score, 4) if drop_score is not None else None,
                "metric": metric,
            }
            if rows_lost_pct > 0.10:
                delta_str = (
                    f" and {drop_score - imp_score:+.3f} {metric} vs. imputing"
                    if drop_score is not None
                    else ""
                )
                findings.append(
                    Finding(
                        severity=Severity.WARNING if rows_lost_pct > 0.25 else Severity.INFO,
                        title=f"Dropping null rows loses {rows_lost_pct:.0%} of data",
                        detail=(
                            f"Naive `drop_nulls()` discards {rows_lost_pct:.1%} of rows{delta_str}."
                        ),
                        evidence=simulation,
                        check_type="missing_simulation",
                    )
                )

    return {
        "null_rates": null_rates,
        "clusters": clusters,
        "mnar_columns": mnar_columns,
        "simulation": simulation,
    }, findings
