"""Core serializable report models and Markdown/PDF exporters (Phase 0 & Phase 1.5)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from jinja2 import Template
from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Severity levels for diagnostic findings, ordered from lowest to highest."""

    INFO = "info"
    WARNING = "warning"
    DANGER = "danger"
    BLOCKER = "blocker"


_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.BLOCKER: 0,
    Severity.DANGER: 1,
    Severity.WARNING: 2,
    Severity.INFO: 3,
}

_MARKDOWN_TEMPLATE = Template(
    """# Dataset Doctor Report: {{ report.dataset_name }}

- **Generated:** {{ report.generated_at.strftime("%Y-%m-%d %H:%M UTC") }}
- **Rows:** {{ "{:,}".format(report.n_rows) }} | **Columns:** {{ report.n_cols }}{% if report.sampled_rows %} | **Sampled Rows:** {{ "{:,}".format(report.sampled_rows) }}{% endif %}
{% if report.target_column %}- **Target:** `{{ report.target_column }}` ({{ report.task_type or "unspecified" }}){% endif %}

## Findings Summary ({{ ordered_findings | length }})

{% if not ordered_findings -%}
No findings recorded.
{%- else -%}
| Severity | Check | Column | Title |
| --- | --- | --- | --- |
{% for f in ordered_findings -%}
| **{{ f.severity.value | upper }}** | {{ f.check_type }} | {{ "`" + f.column + "`" if f.column else "—" }} | {{ f.title }} |
{% endfor %}

## Detailed Findings

{% for f in ordered_findings -%}
### [{{ f.severity.value | upper }}] {{ f.title }}
{% if f.column %}- **Column:** `{{ f.column }}`{% endif %}
- **Check:** `{{ f.check_type }}`
- **Detail:** {{ f.detail }}
{% if f.suggested_fix_code %}
```python
{{ f.suggested_fix_code }}
```
{% endif %}
{% endfor -%}
{%- endif %}
"""
)


class Finding(BaseModel):
    """A single diagnostic finding produced by any Dataset Doctor module."""

    severity: Severity
    title: str
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    suggested_fix_code: str | None = None
    check_type: str = "general"
    column: str | None = None


class Report(BaseModel):
    """Serializable top-level diagnostic report."""

    dataset_name: str = "dataset"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    n_rows: int = 0
    n_cols: int = 0
    sampled_rows: int | None = None
    target_column: str | None = None
    task_type: Literal["classification", "regression"] | None = None
    findings: list[Finding] = Field(default_factory=list)
    profile: dict[str, Any] = Field(default_factory=dict)
    hygiene: dict[str, Any] = Field(default_factory=dict)
    target_summary: dict[str, Any] = Field(default_factory=dict)
    leakage: dict[str, Any] = Field(default_factory=dict)
    missingness: dict[str, Any] = Field(default_factory=dict)
    drift: dict[str, Any] = Field(default_factory=dict)
    correlation: dict[str, Any] = Field(default_factory=dict)
    fairness: dict[str, Any] = Field(default_factory=dict)

    def sorted_findings(self) -> list[Finding]:
        """Return findings sorted from most severe (blocker) to least severe (info)."""
        return sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity])

    def add_finding(self, finding: Finding) -> None:
        """Append a finding to the report."""
        self.findings.append(finding)

    def add_findings(self, findings: list[Finding]) -> None:
        """Append multiple findings to the report."""
        self.findings.extend(findings)

    def max_severity(self) -> Severity | None:
        """Return the highest severity present in findings, or None if empty."""
        ordered = self.sorted_findings()
        return ordered[0].severity if ordered else None

    def to_markdown(self) -> str:
        """Render the report via Jinja2 into Markdown."""
        return _MARKDOWN_TEMPLATE.render(
            report=self,
            ordered_findings=self.sorted_findings(),
        )

    def to_pdf_bytes(self) -> bytes:
        """Render a clean PDF summary using fpdf2."""
        from fpdf import FPDF, XPos, YPos  # type: ignore[import-untyped]

        def _ascii_safe(text: str) -> str:
            return text.encode("latin-1", errors="replace").decode("latin-1")

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(
            pdf.epw,
            10,
            _ascii_safe(f"Dataset Doctor Report: {self.dataset_name}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        pdf.set_font("Helvetica", "", 10)
        meta = f"Rows: {self.n_rows:,} | Columns: {self.n_cols}"
        if self.target_column:
            meta += f" | Target: {self.target_column} ({self.task_type or 'unspecified'})"
        pdf.cell(pdf.epw, 7, _ascii_safe(meta), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        ordered = self.sorted_findings()
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            pdf.epw,
            8,
            f"Findings ({len(ordered)})",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        if not ordered:
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(pdf.epw, 7, "No findings recorded.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            for f in ordered:
                pdf.set_x(pdf.l_margin)
                pdf.set_font("Helvetica", "B", 10)
                col_part = f" [{f.column}]" if f.column else ""
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    _ascii_safe(f"[{f.severity.value.upper()}]{col_part} {f.title}"),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                )
                pdf.set_x(pdf.l_margin)
                pdf.set_font("Helvetica", "", 9)
                pdf.multi_cell(
                    pdf.epw,
                    5,
                    _ascii_safe(f.detail),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                )
                if f.suggested_fix_code:
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font("Courier", "", 8)
                    pdf.multi_cell(
                        pdf.epw,
                        4,
                        _ascii_safe(f.suggested_fix_code),
                        new_x=XPos.LMARGIN,
                        new_y=YPos.NEXT,
                    )
                pdf.ln(2)

        return bytes(pdf.output())

    def export_pdf(self, path: str | Path) -> Path:
        """Write PDF report to disk and return the Path."""
        out = Path(path)
        out.write_bytes(self.to_pdf_bytes())
        return out
