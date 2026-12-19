"""Statistical hygiene checks: duplicates, constants, IDs, string inconsistencies (Phase 1.4)."""

from __future__ import annotations

from typing import Any

import polars as pl

from doctor.report import Finding, Severity


def check_hygiene(
    df: pl.DataFrame,
    target_column: str | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Run statistical hygiene checks on a materialized sample DataFrame."""
    findings: list[Finding] = []
    n_rows = df.height
    if n_rows == 0:
        return {"exact_duplicates": 0, "near_duplicates": 0}, findings

    # 1. Exact duplicate rows
    dup_mask = df.is_duplicated()
    exact_dups = int(dup_mask.sum())
    if exact_dups > 0:
        dup_pct = exact_dups / n_rows
        sev = Severity.DANGER if dup_pct > 0.05 else Severity.WARNING
        findings.append(
            Finding(
                severity=sev,
                title=f"Exact duplicate rows detected ({exact_dups:,})",
                detail=(
                    f"{exact_dups:,} rows ({dup_pct:.1%}) are exact duplicates. "
                    "Duplicates across train/test splits cause silent leakage."
                ),
                evidence={"exact_duplicates": exact_dups, "pct": round(dup_pct, 4)},
                suggested_fix_code="df = df.unique(maintain_order=True)",
                check_type="exact_duplicates",
            )
        )

    # 2. Near-duplicate rows (numeric columns rounded to 3 decimals)
    float_cols = [c for c in df.columns if df[c].dtype.is_float()]
    near_dups = 0
    if float_cols:
        rounded = df.with_columns([pl.col(c).round(3) for c in float_cols])
        near_dups = int(rounded.is_duplicated().sum()) - exact_dups
        if near_dups > 0:
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"Near-duplicate rows detected ({near_dups:,})",
                    detail=(
                        f"{near_dups:,} additional rows become duplicates when floating-point "
                        "columns are rounded to 3 decimal places."
                    ),
                    evidence={"near_duplicates": near_dups},
                    check_type="near_duplicates",
                )
            )

    # 3. Per-column hygiene: constant, quasi-constant, suspicious ID, whitespace/case
    constant_cols: list[str] = []
    quasi_constant_cols: list[str] = []
    id_cols: list[str] = []

    for col in df.columns:
        if col == target_column:
            continue
        series = df[col]
        non_null = series.drop_nulls()
        if non_null.len() == 0:
            constant_cols.append(col)
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"All-null column '{col}'",
                    detail=f"`{col}` contains 100% null values and carries no signal.",
                    evidence={"n_unique": 0},
                    suggested_fix_code=f"df = df.drop({col!r})",
                    check_type="constant_column",
                    column=col,
                )
            )
            continue

        n_unique = int(non_null.n_unique())
        if n_unique <= 1:
            constant_cols.append(col)
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"Constant column '{col}'",
                    detail=f"`{col}` has only 1 unique non-null value and adds zero information.",
                    evidence={"n_unique": n_unique},
                    suggested_fix_code=f"df = df.drop({col!r})",
                    check_type="constant_column",
                    column=col,
                )
            )
            continue

        # Quasi-constant (>= 99.9% single value, when n_rows >= 100)
        if non_null.len() >= 100:
            top_count = int(non_null.value_counts(sort=True).head(1)["count"].item())
            top_ratio = top_count / non_null.len()
            if top_ratio >= 0.999:
                quasi_constant_cols.append(col)
                findings.append(
                    Finding(
                        severity=Severity.INFO,
                        title=f"Quasi-constant column '{col}' ({top_ratio:.2%})",
                        detail=f"A single value accounts for {top_ratio:.2%} of `{col}`.",
                        evidence={"top_ratio": round(top_ratio, 5)},
                        suggested_fix_code=f"df = df.drop({col!r})",
                        check_type="quasi_constant_column",
                        column=col,
                    )
                )

        # Suspicious ID detection: n_unique == n_rows
        if n_rows >= 10 and n_unique == n_rows:
            id_cols.append(col)
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    title=f"Suspicious ID / row-index column '{col}'",
                    detail=(
                        f"`{col}` has {n_unique:,} unique values across {n_rows:,} rows "
                        "(100% unique). Including IDs as features causes overfitting or leakage."
                    ),
                    evidence={"n_unique": n_unique, "n_rows": n_rows},
                    suggested_fix_code=f"df = df.drop({col!r})",
                    check_type="suspicious_id",
                    column=col,
                )
            )

        # Whitespace / case inconsistencies in string columns
        if series.dtype in (pl.String, pl.Utf8) and n_unique <= 500:
            raw_unique = n_unique
            norm_unique = int(
                non_null.cast(pl.String).str.strip_chars().str.to_lowercase().n_unique()
            )
            if norm_unique < raw_unique:
                diff = raw_unique - norm_unique
                findings.append(
                    Finding(
                        severity=Severity.WARNING,
                        title=f"Case/whitespace inconsistencies in '{col}'",
                        detail=(
                            f"`{col}` has {raw_unique} distinct raw values that collapse to "
                            f"{norm_unique} after stripping whitespace and lowercasing ({diff} variants)."
                        ),
                        evidence={"raw_unique": raw_unique, "normalized_unique": norm_unique},
                        suggested_fix_code=(
                            f"df = df.with_columns(\n"
                            f"    pl.col({col!r}).str.strip_chars().str.to_lowercase()\n"
                            f")"
                        ),
                        check_type="string_inconsistency",
                        column=col,
                    )
                )

    return {
        "exact_duplicates": exact_dups,
        "near_duplicates": near_dups,
        "constant_columns": constant_cols,
        "quasi_constant_columns": quasi_constant_cols,
        "suspicious_id_columns": id_cols,
    }, findings
