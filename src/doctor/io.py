"""File loading, delimiter sniffing, and stratified sampling (Phase 1.1)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import polars as pl

_CANDIDATE_DELIMITERS = [",", "\t", ";", "|"]


@dataclass
class LoadedDataset:
    """Holds both the full lazy frame and a materialized sample."""

    lazy: pl.LazyFrame
    sample: pl.DataFrame
    n_rows: int
    n_cols: int
    delimiter: str | None = None
    source_path: Path | None = None


def sniff_delimiter(path: Path, sample_bytes: int = 10_240) -> str:
    """Sniff CSV delimiter from the first 10KB of a text file."""
    with path.open("rb") as fh:
        raw = fh.read(sample_bytes)
    text = raw.decode("utf-8", errors="replace")
    if not text.strip():
        return ","

    try:
        dialect = csv.Sniffer().sniff(text, delimiters="".join(_CANDIDATE_DELIMITERS))
        if dialect.delimiter in _CANDIDATE_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass

    first_lines = text.splitlines()[:10]
    joined = "\n".join(first_lines)
    counts = {delim: joined.count(delim) for delim in _CANDIDATE_DELIMITERS}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] > 0 else ","


def _stratified_sample(
    lazy: pl.LazyFrame,
    n_rows: int,
    target_column: str,
    max_sample_rows: int,
    seed: int = 42,
) -> pl.DataFrame:
    """Sample up to max_sample_rows stratified by target_column."""
    schema = lazy.collect_schema()
    if target_column not in schema:
        return lazy.collect().sample(n=max_sample_rows, seed=seed)

    fraction = max_sample_rows / n_rows
    target_dtype = schema[target_column]

    if target_dtype.is_numeric() and not target_dtype.is_integer():
        df_with_stratum = lazy.with_columns(
            pl.col(target_column)
            .qcut(10, allow_duplicates=True)
            .cast(pl.String)
            .fill_null("__null__")
            .alias("__doctor_stratum__")
        ).collect()
        stratum_col = "__doctor_stratum__"
    else:
        df_with_stratum = lazy.collect()
        stratum_col = target_column

    counts = df_with_stratum.group_by(stratum_col).len()
    if counts.height > 200 or counts.height == 0:
        out = df_with_stratum.sample(n=max_sample_rows, seed=seed)
    else:
        parts = []
        for row in counts.iter_rows(named=True):
            val = row[stratum_col]
            group_n = row["len"]
            take_n = max(1, min(group_n, round(group_n * fraction)))
            if val is None:
                sub = df_with_stratum.filter(pl.col(stratum_col).is_null())
            else:
                sub = df_with_stratum.filter(pl.col(stratum_col) == val)
            if sub.height > take_n:
                sub = sub.sample(n=take_n, seed=seed)
            parts.append(sub)
        out = pl.concat(parts) if parts else df_with_stratum.head(max_sample_rows)
        if out.height > max_sample_rows:
            out = out.sample(n=max_sample_rows, seed=seed)

    if "__doctor_stratum__" in out.columns:
        out = out.drop("__doctor_stratum__")
    return out


def load(
    path: str | Path,
    target_column: str | None = None,
    max_sample_rows: int = 500_000,
    seed: int = 42,
) -> LoadedDataset:
    """Load a CSV, TSV, or Parquet file lazily and return a stratified/capped sample."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    suffix = file_path.suffix.lower()
    delimiter: str | None = None

    if suffix in {".parquet", ".pq"}:
        lazy = pl.scan_parquet(file_path)
    else:
        delimiter = "\t" if suffix == ".tsv" else sniff_delimiter(file_path)
        try:
            lazy = pl.scan_csv(
                file_path,
                separator=delimiter,
                infer_schema_length=10_000,
                ignore_errors=True,
                try_parse_dates=True,
            )
        except (pl.exceptions.PolarsError, OSError):
            lazy = pl.scan_csv(
                file_path,
                separator=delimiter,
                infer_schema_length=0,
                ignore_errors=True,
            )

    schema = lazy.collect_schema()
    n_cols = len(schema)
    n_rows = int(lazy.select(pl.len()).collect().item())

    if n_rows <= max_sample_rows:
        sample = lazy.collect()
    elif target_column and target_column in schema:
        sample = _stratified_sample(lazy, n_rows, target_column, max_sample_rows, seed=seed)
    else:
        sample = lazy.collect().sample(n=max_sample_rows, seed=seed)

    return LoadedDataset(
        lazy=lazy,
        sample=sample,
        n_rows=n_rows,
        n_cols=n_cols,
        delimiter=delimiter,
        source_path=file_path,
    )
