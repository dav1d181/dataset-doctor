"""Headless CLI for CI/CD integration: `doctor audit` and `doctor compare` (Phase 4.2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from doctor.report import Severity
from doctor.sdk import audit, compare

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.WARNING: 1,
    Severity.DANGER: 2,
    Severity.BLOCKER: 3,
}


def _should_fail(max_sev: Severity | None, fail_on: Severity | None) -> bool:
    if max_sev is None or fail_on is None:
        return False
    return _SEVERITY_RANK[max_sev] >= _SEVERITY_RANK[fail_on]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doctor", description="Dataset Doctor CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit a dataset file")
    p_audit.add_argument("path", type=Path, help="Path to CSV, TSV, or Parquet file")
    p_audit.add_argument("--target", default=None, help="Target column name")
    p_audit.add_argument(
        "--task", choices=["classification", "regression"], default=None, help="ML task type"
    )
    p_audit.add_argument("--date-col", default=None, help="Date/timestamp column for drift checks")
    p_audit.add_argument("--no-ml", action="store_true", help="Skip LightGBM leakage/slice probes")
    p_audit.add_argument(
        "--fail-on",
        choices=["info", "warning", "danger", "blocker"],
        default=None,
        help="Exit non-zero if any finding meets or exceeds this severity",
    )
    p_audit.add_argument("--out-json", type=Path, default=None, help="Write JSON report to path")
    p_audit.add_argument("--out-md", type=Path, default=None, help="Write Markdown report to path")

    p_cmp = sub.add_parser("compare", help="Compare train vs prod datasets for drift")
    p_cmp.add_argument("train_path", type=Path, help="Reference/train dataset path")
    p_cmp.add_argument("prod_path", type=Path, help="Current/prod dataset path")
    p_cmp.add_argument("--target", default=None, help="Optional target column")
    p_cmp.add_argument(
        "--fail-on",
        choices=["info", "warning", "danger", "blocker"],
        default=None,
        help="Exit non-zero if any finding meets or exceeds this severity",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        report = audit(
            args.path,
            target=args.target,
            task_type=args.task,
            date_column=args.date_col,
            run_ml=not args.no_ml,
        )
        if args.out_json:
            args.out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        if args.out_md:
            args.out_md.write_text(report.to_markdown(), encoding="utf-8")
        print(report.to_markdown())
    else:
        report = compare(args.train_path, args.prod_path, target=args.target)
        print(report.to_markdown())

    fail_sev = Severity(args.fail_on) if args.fail_on else None
    if _should_fail(report.max_severity(), fail_sev):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
