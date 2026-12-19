"""Phase 4 tests: Python SDK, CLI exit codes, drift comparison, and FastAPI backend."""

from pathlib import Path

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from doctor import audit, compare
from doctor.api import create_app
from doctor.cli import main as cli_main


def test_sdk_audit_and_cli_fail_on(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    n = 120
    x = rng.normal(size=n)
    y = (x > 0).astype(int)
    df = pl.DataFrame({"x": x, "leaked_y": y, "target": y})

    csv_path = tmp_path / "train.csv"
    df.write_csv(csv_path)

    report = audit(csv_path, target="target", run_ml=True)
    assert report.n_rows == 120
    assert any(f.check_type == "leakage" and f.column == "leaked_y" for f in report.findings)

    out_md = tmp_path / "report.md"
    exit_code = cli_main(
        [
            "audit",
            str(csv_path),
            "--target",
            "target",
            "--fail-on",
            "danger",
            "--out-md",
            str(out_md),
        ]
    )
    assert exit_code == 1
    assert out_md.exists()


def test_sdk_compare_and_cli_compare(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    train = pl.DataFrame({"feat": rng.normal(0, 1, 200), "target": rng.integers(0, 2, 200)})
    prod = pl.DataFrame({"feat": rng.normal(4, 1, 200), "target": rng.integers(0, 2, 200)})

    tr_path = tmp_path / "train.csv"
    pr_path = tmp_path / "prod.csv"
    train.write_csv(tr_path)
    prod.write_csv(pr_path)

    cmp_report = compare(tr_path, pr_path, target="target")
    assert "feat" in cmp_report.drift["drifting_features"]

    exit_code = cli_main(["compare", str(tr_path), str(pr_path), "--fail-on", "warning"])
    assert exit_code == 1


def test_fastapi_report_storage_and_endpoints(tmp_path: Path) -> None:
    app = create_app(db_path=str(tmp_path / "test_reports.db"))
    client = TestClient(app)

    df = pl.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "y"]})
    report = audit(df, run_ml=False)

    post_resp = client.post("/reports", json=report.model_dump(mode="json"))
    assert post_resp.status_code == 200
    rid = post_resp.json()["id"]

    get_resp = client.get(f"/reports/{rid}")
    assert get_resp.status_code == 200
    assert get_resp.json()["n_rows"] == 4

    md_resp = client.get(f"/reports/{rid}/markdown")
    assert md_resp.status_code == 200
    assert "Dataset Doctor Report" in md_resp.text

    svg_resp = client.get(f"/reports/{rid}/og.svg")
    assert svg_resp.status_code == 200
    assert "<svg" in svg_resp.text


def test_demo_churn_fixture_triggers_key_diagnostics(fixtures_dir: Path) -> None:
    demo_path = fixtures_dir / "demo_churn.csv"
    assert demo_path.exists()

    report = audit(
        demo_path,
        target="churned",
        date_column="signup_date",
        sensitive_columns=["region"],
        run_ml=True,
    )
    check_types = {f.check_type for f in report.findings}
    assert "leakage" in check_types
    assert "string_numeric" in check_types
    assert "string_inconsistency" in check_types
    assert "suspicious_id" in check_types
    assert "temporal_drift" in check_types
