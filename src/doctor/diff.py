"""Structured report diffing across dataset versions (Phase 3.3)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from doctor.report import Finding, Report


class ReportDiff(BaseModel):
    """Comparison of findings between an older report (v1) and a newer report (v2)."""

    resolved: list[Finding] = Field(default_factory=list)
    new: list[Finding] = Field(default_factory=list)
    persisting: list[Finding] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary of resolved, new, and persisting findings."""
        lines = [
            "# Dataset Doctor — Report Diff",
            "",
            f"- **Resolved:** {len(self.resolved)}",
            f"- **New:** {len(self.new)}",
            f"- **Persisting:** {len(self.persisting)}",
            "",
        ]
        for label, items in (
            ("Resolved", self.resolved),
            ("New", self.new),
            ("Persisting", self.persisting),
        ):
            lines.append(f"## {label} ({len(items)})")
            if not items:
                lines.append("_None_")
            else:
                for f in items:
                    col = f" (`{f.column}`)" if f.column else ""
                    lines.append(f"- **[{f.severity.value.upper()}]** {f.title}{col}")
            lines.append("")
        return "\n".join(lines)


def _finding_key(f: Finding) -> tuple[str, str]:
    """Stable identity key for matching findings across report versions."""
    col_or_title = f.column if f.column is not None else f.title
    return (f.check_type, col_or_title)


def diff_reports(old: Report, new: Report) -> ReportDiff:
    """Compare findings from old report against new report."""
    old_map = {_finding_key(f): f for f in old.findings}
    new_map = {_finding_key(f): f for f in new.findings}

    resolved = [f for k, f in old_map.items() if k not in new_map]
    added = [f for k, f in new_map.items() if k not in old_map]
    persisting = [f for k, f in new_map.items() if k in old_map]

    return ReportDiff(resolved=resolved, new=added, persisting=persisting)
