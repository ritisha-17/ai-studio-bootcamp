"""Persistent SQLite storage for Day 20 assistant feedback.

Uses Python's built-in `sqlite3` module so there are zero extra database
dependencies to install. Enforces uniqueness on `message_id` to prevent
duplicate feedback submissions for the same assistant message.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "feedback.db"


class DuplicateFeedbackError(Exception):
    """Raised when feedback has already been submitted for a message_id."""


def get_feedback_db_path() -> Path:
    """Resolve the feedback SQLite database path from env or default."""
    env_path = os.getenv("FEEDBACK_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


class FeedbackStore:
    """Thread-safe SQLite repository for thumbs-up/thumbs-down feedback."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._explicit_path = db_path
        self._lock = threading.Lock()
        self._ensure_initialized()

    @property
    def db_path(self) -> Path:
        return self._explicit_path if self._explicit_path is not None else get_feedback_db_path()

    def _connect(self) -> sqlite3.Connection:
        path = self.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_initialized(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        message_id TEXT NOT NULL UNIQUE,
                        question TEXT NOT NULL,
                        answer TEXT,
                        rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                        comment TEXT,
                        citations_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def save_feedback(
        self,
        *,
        message_id: str,
        question: str,
        rating: str,
        answer: Optional[str] = None,
        comment: Optional[str] = None,
        citations: Optional[List[str]] = None,
    ) -> Dict:
        """Persist a feedback record with a UTC ISO-8601 timestamp."""
        created_at = datetime.now(timezone.utc).isoformat()
        citations_json = json.dumps(citations or [])

        with self._lock:
            self._ensure_table_unlocked()
            conn = self._connect()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO feedback (
                        message_id, question, answer, rating, comment, citations_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (message_id, question, answer, rating, comment, citations_json, created_at),
                )
                conn.commit()
                record_id = int(cursor.lastrowid)
            except sqlite3.IntegrityError as exc:
                raise DuplicateFeedbackError(
                    f"Feedback has already been submitted for message_id '{message_id}'."
                ) from exc
            finally:
                conn.close()

        return {
            "id": record_id,
            "message_id": message_id,
            "rating": rating,
            "created_at": created_at,
            "status": "recorded",
        }

    def _ensure_table_unlocked(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL UNIQUE,
                    question TEXT NOT NULL,
                    answer TEXT,
                    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                    comment TEXT,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def list_feedback(self, limit: int = 100) -> List[Dict]:
        """Return stored feedback entries ordered newest first."""
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            self._ensure_table_unlocked()
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, message_id, question, answer, rating, comment,
                           citations_json, created_at
                    FROM feedback
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            finally:
                conn.close()

        results: List[Dict] = []
        for row in rows:
            try:
                citations = json.loads(row["citations_json"] or "[]")
            except json.JSONDecodeError:
                citations = []
            results.append(
                {
                    "id": row["id"],
                    "message_id": row["message_id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "rating": row["rating"],
                    "comment": row["comment"],
                    "citations": citations,
                    "created_at": row["created_at"],
                }
            )
        return results

    def get_summary(self) -> Dict[str, int]:
        """Return aggregate counts of stored feedback."""
        with self._lock:
            self._ensure_table_unlocked()
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        COALESCE(SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END), 0) AS thumbs_up,
                        COALESCE(SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END), 0) AS thumbs_down
                    FROM feedback
                    """
                ).fetchone()
            finally:
                conn.close()

        return {
            "total": int(row["total"]) if row else 0,
            "thumbs_up": int(row["thumbs_up"]) if row else 0,
            "thumbs_down": int(row["thumbs_down"]) if row else 0,
        }


feedback_store = FeedbackStore()


def get_feedback_store() -> FeedbackStore:
    """FastAPI dependency returning the shared FeedbackStore."""
    return feedback_store
