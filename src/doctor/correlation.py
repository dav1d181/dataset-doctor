"""Mixed-type correlation matrix, near-duplicate clusters, and VIF (Phase 2.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from doctor.report import Finding, Severity


def _correlation_ratio(categories: np.ndarray, values: np.ndarray) -> float:
    """Compute correlation ratio (eta) between a categorical array and numeric values."""
    mask = np.isfinite(values)
    cats = categories[mask]
    vals = values[mask]
    if len(vals) < 3 or len(np.unique(vals)) < 2:
        return 0.0

    _, inverse = np.unique(cats, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    if n_groups < 2 or n_groups >= len(vals):
        return 0.0

    overall_mean = float(np.mean(vals))
    ss_total = float(np.sum((vals - overall_mean) ** 2))
    if ss_total <= 0:
        return 0.0

    ss_between = 0.0
    for g in range(n_groups):
        grp = vals[inverse == g]
        if len(grp) > 0:
            ss_between += len(grp) * (float(np.mean(grp)) - overall_mean) ** 2
    return float(np.sqrt(max(0.0, min(1.0, ss_between / ss_total))))


def _cramers_v(x: np.ndarray, y: np.ndarray) -> float:
    """Bias-corrected Cramér's V for two categorical arrays."""
    _, x_idx = np.unique(x, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    n_x = int(x_idx.max()) + 1
    n_y = int(y_idx.max()) + 1
    if n_x < 2 or n_y < 2:
        return 0.0
    if n_x > 100 or n_y > 100:
        return 0.0

    contingency = np.zeros((n_x, n_y), dtype=np.float64)
    np.add.at(contingency, (x_idx, y_idx), 1.0)
    n = contingency.sum()
    if n <= 1:
        return 0.0

    chi2, _, _, _ = stats.chi2_contingency(contingency)
    phi2 = chi2 / n
    r, k = contingency.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2_corr / denom))


def _compute_vif(df: pl.DataFrame, numeric_cols: list[str]) -> dict[str, float]:
    """Compute Variance Inflation Factor for numeric columns."""
    if len(numeric_cols) < 2:
        return {}
    clean = df.select([pl.col(c).cast(pl.Float64) for c in numeric_cols]).drop_nulls()
    if clean.height <= len(numeric_cols) + 2:
        return {}

    X = clean.to_numpy()
    stds = X.std(axis=0)
    keep_idx = [i for i, s in enumerate(stds) if s > 1e-12]
    if len(keep_idx) < 2:
        return {}

    X = X[:, keep_idx]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    kept_cols = [numeric_cols[i] for i in keep_idx]

    vifs: dict[str, float] = {}
    for i, col in enumerate(kept_cols):
        y_col = X[:, i]
        X_other = np.delete(X, i, axis=1)
        X_other = np.column_stack([np.ones(len(X_other)), X_other])
        beta, _, _, _ = np.linalg.lstsq(X_other, y_col, rcond=None)
        y_hat = X_other @ beta
        ss_res = float(np.sum((y_col - y_hat) ** 2))
        ss_tot = float(np.sum((y_col - np.mean(y_col)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        vif = 1.0 / max(1e-6, 1.0 - r2)
        vifs[col] = round(float(min(vif, 9999.0)), 2)
    return vifs


def analyze_correlations(
    df: pl.DataFrame,
    target_column: str | None = None,
    cluster_threshold: float = 0.98,
    max_cols: int = 40,
) -> tuple[dict[str, Any], list[Finding]]:
    """Compute mixed-type correlation matrix, near-duplicate clusters, and numeric VIF."""
    findings: list[Finding] = []
    cols = [c for c in df.columns if c != target_column][:max_cols]
    if len(cols) < 2 or df.height < 5:
        return {"columns": cols, "matrix": [], "clusters": [], "vif": {}}, findings

    numeric_cols = [c for c in cols if df[c].dtype.is_numeric()]
    cat_cols = [c for c in cols if df[c].dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Boolean)]
    active_cols = numeric_cols + cat_cols
    n = len(active_cols)
    if n < 2:
        return {"columns": active_cols, "matrix": [], "clusters": [], "vif": {}}, findings

    # Pre-extract arrays
    num_arrays = {c: df[c].cast(pl.Float64).to_numpy() for c in numeric_cols}
    cat_arrays = {
        c: df[c].cast(pl.String).fill_null("__NULL__").to_numpy() for c in cat_cols
    }

    mat = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = active_cols[i], active_cols[j]
            if ci in num_arrays and cj in num_arrays:
                xi, xj = num_arrays[ci], num_arrays[cj]
                mask = np.isfinite(xi) & np.isfinite(xj)
                if np.sum(mask) >= 5 and np.std(xi[mask]) > 0 and np.std(xj[mask]) > 0:
                    rho, _ = stats.spearmanr(xi[mask], xj[mask])
                    val = abs(float(rho)) if np.isfinite(rho) else 0.0
                else:
                    val = 0.0
            elif ci in num_arrays and cj in cat_arrays:
                val = _correlation_ratio(cat_arrays[cj], num_arrays[ci])
            elif ci in cat_arrays and cj in num_arrays:
                val = _correlation_ratio(cat_arrays[ci], num_arrays[cj])
            else:
                val = _cramers_v(cat_arrays[ci], cat_arrays[cj])
            mat[i, j] = mat[j, i] = round(val, 4)

    # Near-duplicate feature clusters (edge >= cluster_threshold)
    visited = [False] * n
    clusters: list[dict[str, Any]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp: list[str] = []
        visited[i] = True
        while stack:
            curr = stack.pop()
            comp.append(active_cols[curr])
            for j in range(n):
                if not visited[j] and mat[curr, j] >= cluster_threshold:
                    visited[j] = True
                    stack.append(j)
        if len(comp) >= 2:
            # Suggest keeping highest completeness, then lowest cardinality
            suggested = min(
                comp,
                key=lambda c: (df[c].null_count(), df[c].n_unique()),
            )
            drop_list = [c for c in comp if c != suggested]
            clusters.append({"columns": sorted(comp), "suggested_keep": suggested})
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"Near-duplicate feature cluster: {', '.join(sorted(comp))}",
                    detail=(
                        f"Features {sorted(comp)} have association >= {cluster_threshold}. "
                        f"Keep `{suggested}` (highest completeness / lowest cardinality) and drop the rest."
                    ),
                    evidence={"columns": sorted(comp), "suggested_keep": suggested},
                    suggested_fix_code=f"df = df.drop({drop_list!r})",
                    check_type="redundant_features",
                    column=suggested,
                )
            )

    # Numeric VIF
    vif = _compute_vif(df, numeric_cols)
    high_vif = {c: v for c, v in vif.items() if v > 10.0}
    if high_vif:
        worst_col = max(high_vif, key=lambda c: high_vif[c])
        findings.append(
            Finding(
                severity=Severity.WARNING,
                title=f"High multicollinearity detected (max VIF={high_vif[worst_col]} in '{worst_col}')",
                detail=(
                    f"{len(high_vif)} numeric feature(s) have VIF > 10: "
                    f"{', '.join(f'`{k}` ({v})' for k, v in high_vif.items())}."
                ),
                evidence={"high_vif": high_vif},
                check_type="high_vif",
                column=worst_col,
            )
        )

    return {
        "columns": active_cols,
        "matrix": mat.tolist(),
        "clusters": clusters,
        "vif": vif,
    }, findings
