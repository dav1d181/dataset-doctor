"""Dataset Doctor — pure Python dataset diagnostics engine."""

from doctor.diff import ReportDiff, diff_reports
from doctor.io import LoadedDataset, load
from doctor.report import Finding, Report, Severity
from doctor.sdk import audit, compare

__all__ = [
    "Finding",
    "LoadedDataset",
    "Report",
    "ReportDiff",
    "Severity",
    "audit",
    "compare",
    "diff_reports",
    "load",
]
__version__ = "0.1.0"
