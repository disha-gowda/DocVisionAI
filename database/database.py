"""SQLite persistence for verification history."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "docvision.db"


def init_database() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                document_type TEXT NOT NULL,
                verification_score REAL NOT NULL,
                status TEXT NOT NULL,
                date TEXT NOT NULL,
                report_path TEXT NOT NULL
            )
            """
        )
        conn.commit()


class DocumentDatabase:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DB_PATH
        init_database()

    def save_verification(
        self,
        name: str,
        document_type: str,
        verification_score: float,
        status: str,
        report_path: str,
    ) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (name, document_type, verification_score, status, date, report_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    document_type,
                    verification_score,
                    status,
                    datetime.now().isoformat(timespec="seconds"),
                    report_path,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, name, document_type, verification_score, status, date, report_path
                FROM documents
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
