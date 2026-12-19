"""High-level Python SDK entrypoints: audit() and compare() (Phase 4.3 & 4.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl

from doctor.correlation import analyze_correlations
from doctor.drift import check_temporal_drift, compare_datasets
from doctor.fairness import analyze_slices
from doctor.hygiene import check_hygiene
from doctor.io import LoadedDataset, load
from doctor.leakage import detect_leakage
from doctor.missing import analyze_missingness
from doctor.profiler import profile_dataframe
from doctor.report import Report
from doctor.target import analyze_target


def _infer_task_type(df: pl.DataFrame, target_column: str) -> Literal["classification", "regression"]:
    """Infer whether target_column is classification or regression."""
    s = df[target_column].drop_nulls()
    if s.dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Boolean):
        return "classification"
    if s.dtype.is_integer() and s.n_unique() <= 20:
        return "classification"
    return "regression"


def audit(
    data: str | Path | pl.DataFrame | LoadedDataset,
    target: str | None = None,
    task_type: Literal["classification", "regression"] | None = None,
    date_column: str | None = None,
    sensitive_columns: list[str] | None = None,
    run_ml: bool = True,
    max_sample_rows: int = 500_000,
) -> Report:
    """Run the full Dataset Doctor diagnostic pipeline on a file or DataFrame."""
    if isinstance(data, LoadedDataset):
        loaded = data
        name = loaded.source_path.name if loaded.source_path else "dataset"
    elif isinstance(data, pl.DataFrame):
        loaded = LoadedDataset(
            lazy=data.lazy(),
            sample=data,
            n_rows=data.height,
            n_cols=data.width,
        )
        name = "dataframe"
    else:
        path = Path(data)
        loaded = load(path, target_column=target, max_sample_rows=max_sample_rows)
        name = path.name

    sample = loaded.sample
    inferred_task: Literal["classification", "regression"] | None = task_type
    if target and target in sample.columns and inferred_task is None:
        inferred_task = _infer_task_type(sample, target)

    report = Report(
        dataset_name=name,
        n_rows=loaded.n_rows,
        n_cols=loaded.n_cols,
        sampled_rows=sample.height if sample.height < loaded.n_rows else None,
        target_column=target,
        task_type=inferred_task,
    )

    profile_data, profile_findings = profile_dataframe(sample, full_lazy=loaded.lazy)
    report.profile = profile_data
    report.add_findings(profile_findings)

    hygiene_data, hygiene_findings = check_hygiene(sample, target_column=target)
    report.hygiene = hygiene_data
    report.add_findings(hygiene_findings)

    if target and target in sample.columns and inferred_task is not None:
        target_data, target_findings = analyze_target(sample, target, inferred_task)
        report.target_summary = target_data
        report.add_findings(target_findings)

    missing_data, missing_findings = analyze_missingness(
        sample,
        target_column=target,
        task_type=inferred_task if run_ml else None,
        full_lazy=loaded.lazy,
    )
    report.missingness = missing_data
    report.add_findings(missing_findings)

    corr_data, corr_findings = analyze_correlations(sample, target_column=target)
    report.correlation = corr_data
    report.add_findings(corr_findings)

    if date_column and date_column in sample.columns:
        drift_data, drift_findings = check_temporal_drift(sample, date_column)
        report.drift = drift_data
        report.add_findings(drift_findings)

    if run_ml and target and target in sample.columns and inferred_task is not None:
        leak_data, leak_findings = detect_leakage(
            sample, target, inferred_task, date_column=date_column
        )
        report.leakage = leak_data
        report.add_findings(leak_findings)

        fairness_data, fairness_findings = analyze_slices(
            sample,
            target,
            task_type=inferred_task,
            sensitive_columns=sensitive_columns,
        )
        report.fairness = fairness_data
        report.add_findings(fairness_findings)

    return report


def compare(
    train_data: str | Path | pl.DataFrame,
    prod_data: str | Path | pl.DataFrame,
    target: str | None = None,
    psi_threshold: float = 0.25,
) -> Report:
    """Compare a training/reference dataset against a production/current dataset."""
    tr_df = train_data if isinstance(train_data, pl.DataFrame) else load(train_data).sample
    pr_df = prod_data if isinstance(prod_data, pl.DataFrame) else load(prod_data).sample

    tr_name = "train" if isinstance(train_data, pl.DataFrame) else Path(train_data).name
    pr_name = "prod" if isinstance(prod_data, pl.DataFrame) else Path(prod_data).name

    drift_data, drift_findings = compare_datasets(
        tr_df, pr_df, target_column=target, psi_threshold=psi_threshold
    )
    report = Report(
        dataset_name=f"{tr_name} vs {pr_name}",
        n_rows=pr_df.height,
        n_cols=pr_df.width,
        target_column=target,
        drift=drift_data,
    )
    report.add_findings(drift_findings)
    return report
