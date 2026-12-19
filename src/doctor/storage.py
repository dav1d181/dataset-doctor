"""SQLite persistence for serialized Report objects (Phase 3.3 & Phase 4.1)."""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

from doctor.report import Report


class ReportStore:
    """Lightweight SQLite store for saving and retrieving Report JSONs."""

    def __init__(self, db_path: str | Path = "reports.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save(self, report: Report, report_id: str | None = None) -> str:
        """Persist a Report and return its ID."""
        rid = report_id or uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO reports (id, dataset_name, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    rid,
                    report.dataset_name,
                    report.generated_at.isoformat(),
                    report.model_dump_json(),
                ),
            )
        return rid

    def get(self, report_id: str) -> Report | None:
        """Retrieve a Report by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM reports WHERE id = ?", (report_id,)
            ).fetchone()
        if row is None:
            return None
        return Report.model_validate_json(row[0])

    def list_recent(self, limit: int = 20) -> list[dict[str, str]]:
        """List recent stored report metadata."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, dataset_name, created_at FROM reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "dataset_name": r[1], "created_at": r[2]}
            for r in rows
        ]
