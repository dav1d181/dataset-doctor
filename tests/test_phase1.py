"""Phase 1 tests: io, profiler, target, hygiene, and report export."""

from pathlib import Path

import numpy as np
import polars as pl

from doctor.hygiene import check_hygiene
from doctor.io import load
from doctor.profiler import profile_dataframe
from doctor.report import Report
from doctor.target import analyze_target


def test_io_sniffing_parquet_and_stratified_sampling(tmp_path: Path) -> None:
    # Semicolon-delimited CSV
    csv_path = tmp_path / "semicolon.csv"
    lines = ["id;category;target"]
    for i in range(120):
        cls = "rare" if i < 12 else "common"
        lines.append(f"{i};cat_{i % 3};{cls}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    loaded = load(csv_path, target_column="target", max_sample_rows=50)
    assert loaded.delimiter == ";"
    assert loaded.n_rows == 120
    assert loaded.sample.height == 50
    # Rare class (10%) should be preserved in stratified sample (~5 rows)
    rare_count = loaded.sample.filter(pl.col("target") == "rare").height
    assert 3 <= rare_count <= 8

    # Parquet round-trip
    pq_path = tmp_path / "data.parquet"
    loaded.sample.write_parquet(pq_path)
    loaded_pq = load(pq_path)
    assert loaded_pq.delimiter is None
    assert loaded_pq.n_rows == 50


def test_profiler_string_numerics_and_semantics() -> None:
    df = pl.DataFrame(
        {
            "price_str": ["$1,200.50", "$340.00", "$99.99", "$15.00", "$500.00"],
            "flag_str": ["TRUE", "FALSE", "TRUE", "FALSE", "TRUE"],
            "email": ["a@b.com", "c@d.org", "e@f.io", "g@h.net", "i@j.co"],
            "latitude": [37.77, 40.71, 34.05, 41.87, 47.60],
            "zip": ["94107", "10001", "90001", "60601", "98101"],
        }
    )
    profile, findings = profile_dataframe(df)
    assert profile["n_cols"] == 5
    assert "numeric" in profile["columns"]["latitude"]
    assert profile["columns"]["latitude"]["semantic_type"] == "latitude"

    check_types = {f.check_type for f in findings}
    assert "string_numeric" in check_types
    assert "string_boolean" in check_types
    assert "semantic_type" in check_types


def test_target_imbalance_and_regression_diagnostics() -> None:
    # 20:1 imbalance
    df_cls = pl.DataFrame({"y": ["no"] * 200 + ["yes"] * 10})
    summary_cls, findings_cls = analyze_target(df_cls, "y", "classification")
    assert summary_cls["imbalance_ratio"] == 20.0
    assert any(f.check_type == "target_imbalance" for f in findings_cls)

    # Skewed heavy-tailed regression target with negative value
    rng = np.random.default_rng(42)
    vals = np.concatenate([rng.exponential(scale=10.0, size=200), [-5.0, 500.0]])
    df_reg = pl.DataFrame({"y": vals})
    summary_reg, findings_reg = analyze_target(df_reg, "y", "regression")
    assert summary_reg["negative_count"] == 1
    reg_checks = {f.check_type for f in findings_reg}
    assert "target_skew" in reg_checks
    assert "target_negatives" in reg_checks


def test_hygiene_checks_and_pdf_export(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "row_id": list(range(12)) + [0],  # 13 rows with 1 exact duplicate
            "const_col": ["same"] * 13,
            "state": ["NY", " ny ", "CA", "ca", "TX"] * 2 + ["NY", "CA", "NY"],
            "val": [1.0, 2.0, 3.0, 4.0, 5.0] * 2 + [6.0, 7.0, 1.0],
        }
    )
    hygiene_data, findings = check_hygiene(df)
    assert hygiene_data["exact_duplicates"] >= 2
    assert "const_col" in hygiene_data["constant_columns"]

    check_types = {f.check_type for f in findings}
    assert "exact_duplicates" in check_types
    assert "constant_column" in check_types
    assert "string_inconsistency" in check_types

    report = Report(dataset_name="hygiene.csv", n_rows=13, n_cols=4)
    report.add_findings(findings)
    md = report.to_markdown()
    assert "Dataset Doctor Report: hygiene.csv" in md
    pdf_path = report.export_pdf(tmp_path / "report.pdf")
    assert pdf_path.read_bytes().startswith(b"%PDF-")
