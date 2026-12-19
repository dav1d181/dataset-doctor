"""Phase 0 smoke tests for package imports and Report serialization."""

import json

from doctor import Finding, Report, Severity


def test_report_serialization_and_sorting() -> None:
    report = Report(dataset_name="smoke.csv", n_rows=100, n_cols=4)
    report.add_finding(
        Finding(
            severity=Severity.INFO,
            title="Info note",
            detail="Just an info note",
            check_type="profiler",
        )
    )
    report.add_finding(
        Finding(
            severity=Severity.BLOCKER,
            title="Critical leakage",
            detail="Target leaked in feature_x",
            evidence={"auc": 0.999},
            suggested_fix_code="df = df.drop('feature_x')",
            check_type="leakage",
            column="feature_x",
        )
    )

    ordered = report.sorted_findings()
    assert [f.severity for f in ordered] == [Severity.BLOCKER, Severity.INFO]

    payload = json.loads(report.model_dump_json())
    restored = Report.model_validate(payload)
    assert restored.dataset_name == "smoke.csv"
    assert len(restored.findings) == 2
    assert "Critical leakage" in restored.to_markdown()
