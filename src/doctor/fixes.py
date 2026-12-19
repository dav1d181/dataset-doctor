"""Tested library of one-click data cleaning & modeling fix snippets (Phase 3.2)."""

from __future__ import annotations

import polars as pl


def fix_drop_duplicates(df: pl.DataFrame) -> pl.DataFrame:
    """Remove exact duplicate rows while preserving order."""
    return df.unique(maintain_order=True)


def fix_strip_lowercase(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Normalize whitespace and casing on a string column."""
    return df.with_columns(pl.col(column).str.strip_chars().str.to_lowercase())


def fix_encode_is_missing(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Add an explicit binary missingness indicator column."""
    return df.with_columns(
        pl.col(column).is_null().cast(pl.Int8).alias(f"{column}_is_missing")
    )


def fix_parse_numeric_string(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Strip currency/comma/percent symbols and parse string column as Float64."""
    return df.with_columns(
        pl.col(column)
        .str.replace_all(r"[$,%\s]", "")
        .cast(pl.Float64, strict=False)
    )


def fix_extract_datetime_features(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Extract year, month, day, and weekday from a Date/Datetime column."""
    return df.with_columns(
        [
            pl.col(column).dt.year().alias(f"{column}_year"),
            pl.col(column).dt.month().alias(f"{column}_month"),
            pl.col(column).dt.day().alias(f"{column}_day"),
            pl.col(column).dt.weekday().alias(f"{column}_weekday"),
        ]
    )


def fix_winsorize(
    df: pl.DataFrame,
    column: str,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pl.DataFrame:
    """Clip extreme values in a numeric column to [lower_q, upper_q] quantiles."""
    lo = float(df[column].quantile(lower_q))  # type: ignore[arg-type]
    hi = float(df[column].quantile(upper_q))  # type: ignore[arg-type]
    return df.with_columns(pl.col(column).clip(lower_bound=lo, upper_bound=hi))


def fix_drop_columns(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Drop leaky, constant, or redundant columns."""
    existing = [c for c in columns if c in df.columns]
    return df.drop(existing)


FIX_REGISTRY = {
    "drop_duplicates": fix_drop_duplicates,
    "strip_lowercase": fix_strip_lowercase,
    "encode_is_missing": fix_encode_is_missing,
    "parse_numeric_string": fix_parse_numeric_string,
    "extract_datetime_features": fix_extract_datetime_features,
    "winsorize": fix_winsorize,
    "drop_columns": fix_drop_columns,
}
