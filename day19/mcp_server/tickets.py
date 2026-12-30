"""Persistent SQLite storage and validation for OpsPilot service tickets."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DAY19_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = DAY19_DIR / "data" / "service_tickets.db"

ALLOWED_CATEGORIES = ("hardware", "software", "network", "facilities", "access", "other")
ALLOWED_PRIORITIES = ("low", "medium", "high", "critical")

MIN_DESCRIPTION_LENGTH = 10
MAX_DESCRIPTION_LENGTH = 2000
MAX_REQUESTER_LENGTH = 120


def resolve_db_path(db_path: Optional[Path] = None) -> Path:
    """Resolve the SQLite database path from argument, env var, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("TICKETS_DB_PATH", "").strip()
    if env_path:
        path = Path(env_path)
        return path if path.is_absolute() else (DAY19_DIR / path)
    return DEFAULT_DB_PATH


def _connect(db_path: Path) -> sqlite3.Connection:
    """Ensure parent directory exists and return a configured SQLite connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> Path:
    """Initialize the SQLite schema if it does not already exist."""
    resolved = resolve_db_path(db_path)
    with _connect(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL UNIQUE,
                issue_description TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                requester TEXT NOT NULL DEFAULT 'Unassigned',
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return resolved


def validate_ticket_input(
    issue_description: str,
    category: str,
    priority: str = "medium",
    requester: str = "",
) -> Dict[str, str]:
    """Validate and normalize ticket input fields.

    Raises:
        ValueError: With a clear message if any required field is missing or invalid.
    """
    if not isinstance(issue_description, str):
        raise ValueError("issue_description must be a string.")
    description = issue_description.strip()
    if not description:
        raise ValueError("issue_description is required and cannot be empty.")
    if len(description) < MIN_DESCRIPTION_LENGTH:
        raise ValueError(
            f"issue_description must be at least {MIN_DESCRIPTION_LENGTH} characters long."
        )
    if len(description) > MAX_DESCRIPTION_LENGTH:
        raise ValueError(
            f"issue_description cannot exceed {MAX_DESCRIPTION_LENGTH} characters."
        )

    if not isinstance(category, str):
        raise ValueError("category must be a string.")
    norm_category = category.strip().lower()
    if not norm_category:
        raise ValueError(
            f"category is required. Allowed values: {', '.join(ALLOWED_CATEGORIES)}."
        )
    if norm_category not in ALLOWED_CATEGORIES:
        raise ValueError(
            f"Invalid category '{category}'. Allowed values: {', '.join(ALLOWED_CATEGORIES)}."
        )

    if not isinstance(priority, str):
        raise ValueError("priority must be a string.")
    norm_priority = priority.strip().lower() or "medium"
    if norm_priority not in ALLOWED_PRIORITIES:
        raise ValueError(
            f"Invalid priority '{priority}'. Allowed values: {', '.join(ALLOWED_PRIORITIES)}."
        )

    if requester is None:
        norm_requester = "Unassigned"
    elif not isinstance(requester, str):
        raise ValueError("requester must be a string.")
    else:
        norm_requester = requester.strip() or "Unassigned"
        if len(norm_requester) > MAX_REQUESTER_LENGTH:
            raise ValueError(f"requester cannot exceed {MAX_REQUESTER_LENGTH} characters.")

    return {
        "issue_description": description,
        "category": norm_category,
        "priority": norm_priority,
        "requester": norm_requester,
    }


def create_ticket(
    issue_description: str,
    category: str,
    priority: str = "medium",
    requester: str = "",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and persist a new service ticket in SQLite, returning confirmation."""
    cleaned = validate_ticket_input(
        issue_description=issue_description,
        category=category,
        priority=priority,
        requester=requester,
    )
    resolved = init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()

    with _connect(resolved) as conn:
        cursor = conn.execute(
            """
            INSERT INTO service_tickets (
                ticket_id, issue_description, category, priority, requester, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "PENDING",
                cleaned["issue_description"],
                cleaned["category"],
                cleaned["priority"],
                cleaned["requester"],
                "open",
                created_at,
            ),
        )
        row_id = cursor.lastrowid
        ticket_id = f"SRV-{row_id:04d}"
        conn.execute(
            "UPDATE service_tickets SET ticket_id = ? WHERE id = ?",
            (ticket_id, row_id),
        )
        conn.commit()

    return {
        "ticket_id": ticket_id,
        "status": "open",
        "category": cleaned["category"],
        "priority": cleaned["priority"],
        "requester": cleaned["requester"],
        "issue_description": cleaned["issue_description"],
        "created_at": created_at,
        "confirmation": (
            f"Service ticket {ticket_id} created with priority '{cleaned['priority']}' "
            f"in category '{cleaned['category']}'."
        ),
    }


def get_ticket(ticket_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted service ticket by its ticket ID."""
    resolved = init_db(db_path)
    with _connect(resolved) as conn:
        row = conn.execute(
            """
            SELECT ticket_id, issue_description, category, priority, requester, status, created_at
            FROM service_tickets
            WHERE ticket_id = ?
            """,
            (ticket_id.strip().upper(),),
        ).fetchone()
    return dict(row) if row is not None else None


def list_tickets(limit: int = 50, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List persisted service tickets ordered from newest to oldest."""
    resolved = init_db(db_path)
    safe_limit = max(1, min(int(limit), 200))
    with _connect(resolved) as conn:
        rows = conn.execute(
            """
            SELECT ticket_id, issue_description, category, priority, requester, status, created_at
            FROM service_tickets
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]
