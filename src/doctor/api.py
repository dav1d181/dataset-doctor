"""FastAPI backend for shareable Dataset Doctor reports (Phase 4.1)."""

from __future__ import annotations

import os
from html import escape

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, Response

from doctor.report import Report, Severity
from doctor.storage import ReportStore


def create_app(db_path: str | None = None) -> FastAPI:
    """Create a FastAPI app backed by SQLite ReportStore."""
    resolved_db = db_path or os.environ.get("DOCTOR_DB_PATH", "reports.db")
    store = ReportStore(resolved_db)
    app = FastAPI(title="Dataset Doctor API", version="0.1.0")

    @app.post("/reports")
    def create_report(report: Report) -> dict[str, str]:
        report_id = store.save(report)
        return {"id": report_id, "url": f"/reports/{report_id}"}

    @app.get("/reports/{report_id}", response_model=Report)
    def get_report(report_id: str) -> Report:
        report = store.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return report

    @app.get("/reports/{report_id}/markdown", response_class=PlainTextResponse)
    def get_report_markdown(report_id: str) -> str:
        report = store.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return report.to_markdown()

    @app.get("/reports/{report_id}/og.svg")
    def get_report_og_svg(report_id: str) -> Response:
        report = store.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="Report not found")
        counts = {s: sum(1 for f in report.findings if f.severity == s) for s in Severity}
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400">'
            '<rect width="800" height="400" fill="#0f172a" rx="16"/>'
            f'<text x="48" y="84" fill="#f8fafc" font-family="sans-serif" font-size="34" font-weight="bold">'
            f'Dataset Doctor: {escape(report.dataset_name)}</text>'
            f'<text x="48" y="140" fill="#94a3b8" font-family="sans-serif" font-size="22">'
            f'Rows: {report.n_rows:,} | Columns: {report.n_cols}</text>'
            f'<text x="48" y="220" fill="#f87171" font-family="sans-serif" font-size="24">'
            f'Blockers: {counts[Severity.BLOCKER]} | Danger: {counts[Severity.DANGER]}</text>'
            f'<text x="48" y="265" fill="#fbbf24" font-family="sans-serif" font-size="24">'
            f'Warnings: {counts[Severity.WARNING]} | Info: {counts[Severity.INFO]}</text>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    return app


app = create_app()
