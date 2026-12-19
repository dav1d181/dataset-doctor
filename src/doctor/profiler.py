"""Basic column profiling, type inference, and semantic sniffing (Phase 1.2)."""

from __future__ import annotations

import re
from typing import Any

import polars as pl

from doctor.report import Finding, Severity

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_URL_RE = re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.IGNORECASE)
_ZIP_RE = re.compile(r"^\d{5}(?:-\d{4})?$")
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
_NUMERIC_STR_RE = re.compile(
    r"^\s*[$€£]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?\s*$|^\s*-?\d+(?:\.\d+)?%?\s*$"
)
_BOOL_STR_VALUES = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}


def _sniff_string_column(series: pl.Series, n_rows: int) -> tuple[dict[str, Any], list[Finding]]:
    """Detect numeric/boolean strings and semantic types (email, URL, ZIP, ID)."""
    col = series.name
    non_null = series.drop_nulls().cast(pl.String)
    if non_null.len() == 0:
        return {}, []

    sample_vals = non_null.head(2000).to_list()
    n_checked = len(sample_vals)
    findings: list[Finding] = []
    extra: dict[str, Any] = {}

    num_matches = sum(1 for v in sample_vals if _NUMERIC_STR_RE.match(v))
    num_rate = num_matches / n_checked
    if num_rate >= 0.80:
        extra["string_numeric_parse_rate"] = round(num_rate, 4)
        findings.append(
            Finding(
                severity=Severity.WARNING,
                title=f"Numeric values stored as strings in '{col}'",
                detail=(
                    f"{num_rate:.0%} of sampled non-null values in `{col}` look numeric "
                    f"(e.g., `{sample_vals[0]}`)."
                ),
                evidence={"parse_rate": round(num_rate, 4), "sample": sample_vals[:5]},
                suggested_fix_code=(
                    f"df = df.with_columns(\n"
                    f"    pl.col({col!r}).str.replace_all(r'[$,%\\s]', '')"
                    f".cast(pl.Float64, strict=False)\n"
                    f")"
                ),
                check_type="string_numeric",
                column=col,
            )
        )
    else:
        bool_matches = sum(1 for v in sample_vals if v.strip().lower() in _BOOL_STR_VALUES)
        bool_rate = bool_matches / n_checked
        distinct_lower = {v.strip().lower() for v in sample_vals}
        if bool_rate >= 0.95 and 1 < len(distinct_lower) <= 2:
            extra["string_bool_parse_rate"] = round(bool_rate, 4)
            findings.append(
                Finding(
                    severity=Severity.INFO,
                    title=f"Boolean values stored as strings in '{col}'",
                    detail=f"`{col}` contains boolean-like strings ({sorted(distinct_lower)}).",
                    evidence={"parse_rate": round(bool_rate, 4), "values": sorted(distinct_lower)},
                    suggested_fix_code=(
                        f"df = df.with_columns(\n"
                        f"    pl.col({col!r}).str.strip_chars().str.to_lowercase()"
                        f".is_in(['true', 'yes', 'y', 't', '1']).alias({col!r})\n"
                        f")"
                    ),
                    check_type="string_boolean",
                    column=col,
                )
            )

    semantic_checks: list[tuple[str, re.Pattern[str], float]] = [
        ("email", _EMAIL_RE, 0.80),
        ("url", _URL_RE, 0.80),
        ("zip_code", _ZIP_RE, 0.80),
        ("uuid", _UUID_RE, 0.80),
    ]
    for sem_name, pattern, threshold in semantic_checks:
        hit_rate = sum(1 for v in sample_vals if pattern.match(v.strip())) / n_checked
        if hit_rate >= threshold:
            extra["semantic_type"] = sem_name
            findings.append(
                Finding(
                    severity=Severity.INFO,
                    title=f"Semantic type detected in '{col}': {sem_name}",
                    detail=f"{hit_rate:.0%} of sampled values in `{col}` match `{sem_name}` format.",
                    evidence={"semantic_type": sem_name, "match_rate": round(hit_rate, 4)},
                    check_type="semantic_type",
                    column=col,
                )
            )
            break

    if "semantic_type" not in extra and n_rows >= 20:
        n_unique = non_null.n_unique()
        if n_unique / max(1, non_null.len()) >= 0.98:
            extra["semantic_type"] = "identifier"
            findings.append(
                Finding(
                    severity=Severity.INFO,
                    title=f"High-cardinality identifier-like column '{col}'",
                    detail=(
                        f"`{col}` has {n_unique:,} unique values "
                        f"({n_unique / non_null.len():.1%} unique)."
                    ),
                    evidence={
                        "n_unique": n_unique,
                        "uniqueness_ratio": round(n_unique / non_null.len(), 4),
                    },
                    check_type="semantic_id",
                    column=col,
                )
            )

    return extra, findings


def _sniff_coordinate_column(series: pl.Series) -> tuple[str | None, Finding | None]:
    """Detect latitude/longitude columns by name + value range."""
    name_lower = series.name.lower()
    non_null = series.drop_nulls().cast(pl.Float64)
    if non_null.len() == 0:
        return None, None
    c_min = float(non_null.min())  # type: ignore[arg-type]
    c_max = float(non_null.max())  # type: ignore[arg-type]
    if any(tok in name_lower for tok in ("lat", "latitude")) and -90.0 <= c_min and c_max <= 90.0:
        return "latitude", Finding(
            severity=Severity.INFO,
            title=f"Coordinate column detected: '{series.name}' (latitude)",
            detail=f"`{series.name}` values fall within [-90, 90] ({c_min:.4f} to {c_max:.4f}).",
            evidence={"semantic_type": "latitude", "min": c_min, "max": c_max},
            check_type="semantic_type",
            column=series.name,
        )
    if (
        any(tok in name_lower for tok in ("lon", "lng", "longitude"))
        and -180.0 <= c_min
        and c_max <= 180.0
    ):
        return "longitude", Finding(
            severity=Severity.INFO,
            title=f"Coordinate column detected: '{series.name}' (longitude)",
            detail=f"`{series.name}` values fall within [-180, 180] ({c_min:.4f} to {c_max:.4f}).",
            evidence={"semantic_type": "longitude", "min": c_min, "max": c_max},
            check_type="semantic_type",
            column=series.name,
        )
    return None, None


def profile_dataframe(
    df: pl.DataFrame,
    full_lazy: pl.LazyFrame | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Compute per-column statistics, string-numeric parse rates, and semantic sniffs."""
    n_rows = df.height
    columns_profile: dict[str, Any] = {}
    findings: list[Finding] = []

    full_nulls: dict[str, int] = {}
    full_rows = n_rows
    if full_lazy is not None:
        full_rows = int(full_lazy.select(pl.len()).collect().item())
        if full_rows > 0:
            null_row = full_lazy.null_count().collect().row(0, named=True)
            full_nulls = {k: int(v) for k, v in null_row.items()}

    for col_name in df.columns:
        series = df[col_name]
        null_count = full_nulls.get(col_name, int(series.null_count()))
        denom = full_rows if full_rows > 0 else 1
        null_pct = round(100.0 * null_count / denom, 2)
        n_unique = int(series.drop_nulls().n_unique())

        top_df = series.drop_nulls().value_counts(sort=True).head(5)
        top_values = [
            {"value": str(row[col_name]), "count": int(row["count"])}
            for row in top_df.iter_rows(named=True)
        ]

        col_info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "null_count": null_count,
            "null_pct": null_pct,
            "n_unique": n_unique,
            "top_5": top_values,
        }

        if series.dtype.is_numeric():
            non_null = series.drop_nulls().cast(pl.Float64)
            if non_null.len() > 0:
                col_info["numeric"] = {
                    "min": float(non_null.min()),  # type: ignore[arg-type]
                    "max": float(non_null.max()),  # type: ignore[arg-type]
                    "mean": float(non_null.mean()),  # type: ignore[arg-type]
                    "median": float(non_null.median()),  # type: ignore[arg-type]
                    "std": float(non_null.std()) if non_null.len() > 1 else 0.0,  # type: ignore[arg-type]
                    "p05": float(non_null.quantile(0.05)),  # type: ignore[arg-type]
                    "p25": float(non_null.quantile(0.25)),  # type: ignore[arg-type]
                    "p75": float(non_null.quantile(0.75)),  # type: ignore[arg-type]
                    "p95": float(non_null.quantile(0.95)),  # type: ignore[arg-type]
                }
            coord_type, coord_finding = _sniff_coordinate_column(series)
            if coord_type and coord_finding:
                col_info["semantic_type"] = coord_type
                findings.append(coord_finding)

        elif series.dtype in (pl.String, pl.Utf8, pl.Categorical):
            extra, str_findings = _sniff_string_column(series, n_rows)
            col_info.update(extra)
            findings.extend(str_findings)

        columns_profile[col_name] = col_info

    return {"n_rows": full_rows, "n_cols": df.width, "columns": columns_profile}, findings
