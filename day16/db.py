"""Day 16 - Safe Read-Only Database Layer (PostgreSQL + SQLite Fallback).

Security controls enforced here (Layer 3 defense-in-depth):
- PostgreSQL mode refuses known admin/superuser role names (`postgres`, `admin`,
  `root`, `superuser`) and checks `pg_roles` privileges before running queries.
- PostgreSQL sessions force `READ ONLY` transactions and a short statement timeout.
- SQLite fallback seeds a local DB strictly from `day3/data/vendor_payments.csv`
  (read-only, never modifies `day3/`), then opens execution connections with
  `mode=ro` URI, `PRAGMA query_only = ON`, and an explicit `sqlite3` authorizer
  callback that denies writes, schema changes, ATTACH, and dangerous pragmas.
- All error messages are sanitized so credentials, DSNs, and internal paths are
  never exposed to callers.
"""

from __future__ import annotations

import csv
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

DAY16_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY16_DIR.parent
DAY3_CSV_PATH = REPO_ROOT / "day3" / "data" / "vendor_payments.csv"
DEFAULT_SQLITE_PATH = DAY16_DIR / "data" / "vendor_payments.db"

FORBIDDEN_PG_USERS = frozenset({"postgres", "admin", "administrator", "root", "superuser", "sa"})

# Regex used to scrub credentials/DSNs from any unexpected exception text.
_DSN_SECRET_RE = re.compile(r"(postgres(?:ql)?://[^:\s]+:)[^@\s]+(@)", re.IGNORECASE)
_PWD_PARAM_RE = re.compile(r"(password\s*=\s*)([^\s;]+)", re.IGNORECASE)

# SQLite authorizer actions permitted on read-only query connections.
_SQLITE_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)


def sanitize_db_error(error: Exception | str) -> str:
    """Scrub any potential credentials, DSN passwords, or secret tokens from DB errors."""
    msg = str(error)
    msg = _DSN_SECRET_RE.sub(r"\1***\2", msg)
    msg = _PWD_PARAM_RE.sub(r"\1***", msg)
    # Keep message concise and strip multi-line driver internals if huge.
    first_line = msg.splitlines()[0].strip() if msg else "Database operation failed."
    return first_line[:240]


@dataclass
class QueryResult:
    """Structured outcome of a database query execution."""

    success: bool
    backend: str
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    execution_ms: float = 0.0
    error: Optional[str] = None
    executed: bool = False


def ensure_sqlite_db(db_path: Optional[Path] = None, csv_path: Optional[Path] = None) -> Path:
    """Ensure the SQLite fallback DB exists and is seeded from Day 3 CSV (read-only read).

    Only the seed step creates/populates the fallback database inside `day16/data/`.
    `day3/data/vendor_payments.csv` is opened strictly read-only.
    """
    target_db = Path(db_path) if db_path else DEFAULT_SQLITE_PATH
    source_csv = Path(csv_path) if csv_path else DAY3_CSV_PATH

    if not source_csv.exists():
        raise FileNotFoundError(f"Day 3 source CSV not found at expected path: {source_csv.name}")

    target_db.parent.mkdir(parents=True, exist_ok=True)

    # Read exact rows from Day 3 CSV (read-only)
    with source_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [
            (
                int(r["vendor_id"]),
                str(r["vendor_name"]).strip(),
                str(r["invoice_number"]).strip(),
                str(r["invoice_date"]).strip(),
                str(r["payment_date"]).strip(),
                float(r["amount"]),
                str(r["status"]).strip(),
            )
            for r in reader
        ]

    # Rebuild idempotently only if missing or empty
    needs_seed = not target_db.exists()
    if not needs_seed:
        try:
            check_conn = sqlite3.connect(f"file:{target_db.as_posix()}?mode=ro", uri=True)
            try:
                count = check_conn.execute("SELECT COUNT(*) FROM vendor_payments").fetchone()[0]
                needs_seed = count != len(rows)
            finally:
                check_conn.close()
        except sqlite3.Error:
            needs_seed = True

    if needs_seed:
        conn = sqlite3.connect(str(target_db))
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vendor_payments (
                    vendor_id      INTEGER NOT NULL,
                    vendor_name    TEXT    NOT NULL,
                    invoice_number TEXT    NOT NULL PRIMARY KEY,
                    invoice_date   TEXT    NOT NULL,
                    payment_date   TEXT    NOT NULL,
                    amount         REAL    NOT NULL CHECK (amount >= 0),
                    status         TEXT    NOT NULL CHECK (status IN ('Paid', 'Pending'))
                )
                """
            )
            conn.execute("DELETE FROM vendor_payments")
            conn.executemany(
                """
                INSERT INTO vendor_payments
                    (vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        finally:
            conn.close()

    return target_db


def _sqlite_read_only_authorizer(
    action: int,
    arg1: Optional[str],
    arg2: Optional[str],
    dbname: Optional[str],
    source: Optional[str],
) -> int:
    """SQLite authorizer callback permitting only read operations on `vendor_payments`."""
    if action == sqlite3.SQLITE_PRAGMA:
        # Allow reading query_only pragma only (required during connection setup).
        if (arg1 or "").lower() == "query_only" and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_READ:
        if (arg1 or "").lower() == "vendor_payments":
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    if action in _SQLITE_ALLOWED_ACTIONS:
        if action == sqlite3.SQLITE_FUNCTION:
            fn_name = (arg2 or "").lower()
            blocked_fns = {
                "load_extension",
                "sqlite_version",
                "sqlite_source_id",
                "sqlite_compileoption_get",
                "sqlite_compileoption_used",
                "randomblob",
                "zeroblob",
                "readfile",
                "writefile",
            }
            if fn_name in blocked_fns:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return sqlite3.SQLITE_DENY


def _validate_postgres_dsn_is_non_admin(dsn: str) -> None:
    """Reject DSNs configured with known admin/superuser role names."""
    parsed = urlparse(dsn)
    username = (parsed.username or "").strip().lower()
    if not username:
        raise ValueError("PostgreSQL DATABASE_URL must specify a dedicated read-only username.")
    if username in FORBIDDEN_PG_USERS:
        raise PermissionError(
            f"Refusing to connect with privileged/admin role '{username}'. "
            "Use the least-privilege read-only role created by setup_readonly.sql."
        )


class ReadOnlyDatabase:
    """Read-only database execution wrapper for PostgreSQL or SQLite fallback."""

    def __init__(
        self,
        backend: Optional[str] = None,
        database_url: Optional[str] = None,
        sqlite_path: Optional[Path] = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        env_backend = (backend or os.getenv("DB_BACKEND", "sqlite")).strip().lower()
        self.database_url = database_url if database_url is not None else os.getenv("DATABASE_URL")
        self.timeout_seconds = timeout_seconds

        env_sqlite = os.getenv("SQLITE_DB_PATH")
        if sqlite_path is not None:
            self.sqlite_path = Path(sqlite_path)
        elif env_sqlite:
            p = Path(env_sqlite)
            self.sqlite_path = p if p.is_absolute() else DAY16_DIR / p
        else:
            self.sqlite_path = DEFAULT_SQLITE_PATH

        if env_backend == "postgres":
            if not self.database_url:
                raise ValueError(
                    "DB_BACKEND is set to 'postgres', but DATABASE_URL is not configured. "
                    "Set DATABASE_URL to your read-only role or switch DB_BACKEND=sqlite."
                )
            _validate_postgres_dsn_is_non_admin(self.database_url)
            self.backend = "postgres"
        elif env_backend == "sqlite":
            self.backend = "sqlite"
            ensure_sqlite_db(self.sqlite_path)
        else:
            raise ValueError(f"Unsupported DB_BACKEND '{env_backend}'. Expected 'postgres' or 'sqlite'.")

    @property
    def dialect(self) -> str:
        """Return SQLGlot dialect name matching the active backend."""
        return "postgres" if self.backend == "postgres" else "sqlite"

    def get_sqlite_ro_connection(self) -> sqlite3.Connection:
        """Open a hardened read-only SQLite connection (URI mode=ro + query_only + authorizer)."""
        ensure_sqlite_db(self.sqlite_path)
        conn = sqlite3.connect(
            f"file:{self.sqlite_path.as_posix()}?mode=ro",
            uri=True,
            timeout=self.timeout_seconds,
        )
        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(_sqlite_read_only_authorizer)

        # Enforce execution deadline via SQLite progress handler
        deadline = time.monotonic() + self.timeout_seconds

        def _check_timeout() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_check_timeout, 1000)
        return conn

    def execute_readonly(self, sql: str) -> QueryResult:
        """Execute a pre-validated SELECT query using the read-only backend."""
        start = time.perf_counter()
        if self.backend == "postgres":
            return self._execute_postgres(sql, start)
        return self._execute_sqlite(sql, start)

    def _execute_sqlite(self, sql: str, start: float) -> QueryResult:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = self.get_sqlite_ro_connection()
            cursor = conn.cursor()
            cursor.execute(sql)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return QueryResult(
                success=True,
                backend="sqlite (read-only fallback)",
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_ms=elapsed_ms,
                executed=True,
            )
        except sqlite3.OperationalError as exc:
            return QueryResult(
                success=False,
                backend="sqlite (read-only fallback)",
                error=f"Database rejected query: {sanitize_db_error(exc)}",
                execution_ms=round((time.perf_counter() - start) * 1000, 2),
                executed=True,
            )
        except sqlite3.DatabaseError as exc:
            return QueryResult(
                success=False,
                backend="sqlite (read-only fallback)",
                error=f"Database error: {sanitize_db_error(exc)}",
                execution_ms=round((time.perf_counter() - start) * 1000, 2),
                executed=True,
            )
        except Exception as exc:
            return QueryResult(
                success=False,
                backend="sqlite (read-only fallback)",
                error=f"Unexpected execution error: {sanitize_db_error(exc)}",
                execution_ms=round((time.perf_counter() - start) * 1000, 2),
                executed=True,
            )
        finally:
            if conn is not None:
                conn.close()

    def _execute_postgres(self, sql: str, start: float) -> QueryResult:
        assert self.database_url is not None
        _validate_postgres_dsn_is_non_admin(self.database_url)

        try:
            import psycopg  # type: ignore
        except ImportError:
            return QueryResult(
                success=False,
                backend="postgres",
                error="PostgreSQL driver `psycopg` is not installed. Run `pip install \"psycopg[binary]\"`.",
                execution_ms=round((time.perf_counter() - start) * 1000, 2),
                executed=False,
            )

        timeout_ms = max(500, int(self.timeout_seconds * 1000))
        try:
            with psycopg.connect(
                self.database_url,
                connect_timeout=int(max(2, self.timeout_seconds)),
                options=f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}",
            ) as conn:
                conn.read_only = True
                with conn.cursor() as cur:
                    # Verify server-side role is strictly non-privileged before executing user SQL
                    cur.execute(
                        "SELECT rolsuper, rolcreatedb, rolcreaterole, rolbypassrls "
                        "FROM pg_roles WHERE rolname = current_user;"
                    )
                    role_flags = cur.fetchone()
                    if role_flags and any(bool(flag) for flag in role_flags):
                        return QueryResult(
                            success=False,
                            backend="postgres",
                            error=(
                                "Connected PostgreSQL role has elevated privileges "
                                "(superuser/createdb/createrole/bypassrls). Refusing to execute query."
                            ),
                            execution_ms=round((time.perf_counter() - start) * 1000, 2),
                            executed=False,
                        )

                    cur.execute(sql)
                    columns = [desc.name for desc in cur.description] if cur.description else []
                    rows = cur.fetchall()
                    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                    return QueryResult(
                        success=True,
                        backend="postgres (read-only role)",
                        columns=columns,
                        rows=rows,
                        row_count=len(rows),
                        execution_ms=elapsed_ms,
                        executed=True,
                    )
        except Exception as exc:
            return QueryResult(
                success=False,
                backend="postgres (read-only role)",
                error=f"PostgreSQL query failed: {sanitize_db_error(exc)}",
                execution_ms=round((time.perf_counter() - start) * 1000, 2),
                executed=False,
            )
