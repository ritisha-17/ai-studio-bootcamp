"""Unit tests for Day 16 AST SQL safety validator (`sql_validator.py`)."""

from __future__ import annotations

import pytest

from sql_validator import validate_sql


# ---------------------------------------------------------------------------
# Valid queries (must PASS)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql,dialect",
    [
        ("SELECT * FROM vendor_payments LIMIT 10;", "postgres"),
        ("SELECT * FROM vendor_payments LIMIT 10;", "sqlite"),
        ("SELECT * FROM public.vendor_payments WHERE status = 'Paid' LIMIT 50;", "postgres"),
        (
            "SELECT vendor_name, SUM(amount) AS total_payment "
            "FROM vendor_payments GROUP BY vendor_name ORDER BY total_payment DESC LIMIT 100;",
            "postgres",
        ),
        (
            "SELECT invoice_number, COUNT(*) AS duplicate_count "
            "FROM vendor_payments GROUP BY invoice_number HAVING COUNT(*) > 1 LIMIT 20;",
            "sqlite",
        ),
        (
            "SELECT DATE_TRUNC('month', payment_date) AS payment_month, SUM(amount) AS monthly_total "
            "FROM vendor_payments GROUP BY payment_month ORDER BY payment_month LIMIT 12;",
            "postgres",
        ),
        (
            "SELECT STRFTIME('%Y-%m-01', payment_date) AS payment_month, SUM(amount) AS monthly_total "
            "FROM vendor_payments GROUP BY payment_month ORDER BY payment_month LIMIT 12;",
            "sqlite",
        ),
        (
            "SELECT COUNT(DISTINCT vendor_id) AS total_vendors FROM vendor_payments LIMIT 1;",
            "postgres",
        ),
        (
            "SELECT AVG(amount) AS average_payment, MAX(amount) AS highest, MIN(amount) AS lowest "
            "FROM vendor_payments WHERE payment_date > invoice_date LIMIT 1;",
            "sqlite",
        ),
        (
            "SELECT vp.vendor_name, ROUND(vp.amount, 2) AS rounded_amt "
            "FROM vendor_payments AS vp WHERE vp.status = 'Pending' LIMIT 10 OFFSET 0;",
            "postgres",
        ),
        (
            "WITH paid AS (SELECT vendor_name, amount FROM vendor_payments WHERE status = 'Paid') "
            "SELECT vendor_name, SUM(amount) AS total FROM paid GROUP BY vendor_name LIMIT 10;",
            "postgres",
        ),
    ],
)
def test_valid_select_queries_pass(sql: str, dialect: str) -> None:
    res = validate_sql(sql, dialect=dialect, max_limit=100)
    assert res.is_valid, f"Expected valid query to pass, got errors: {res.errors}"
    assert res.limit_value is not None and 1 <= res.limit_value <= 100
    assert "vendor_payments" in res.tables_referenced


# ---------------------------------------------------------------------------
# Write / DDL / DCL / utility statements (must FAIL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql,dialect",
    [
        ("INSERT INTO vendor_payments VALUES (104, 'X', 'INV004', '2026-01-01', '2026-01-02', 100, 'Paid');", "postgres"),
        ("UPDATE vendor_payments SET status = 'Paid' WHERE status = 'Pending';", "postgres"),
        ("DELETE FROM vendor_payments WHERE status = 'Pending';", "postgres"),
        ("DROP TABLE vendor_payments;", "postgres"),
        ("ALTER TABLE vendor_payments ADD COLUMN notes TEXT;", "postgres"),
        ("CREATE TABLE evil (id INT);", "postgres"),
        ("TRUNCATE TABLE vendor_payments;", "postgres"),
        ("GRANT ALL ON vendor_payments TO PUBLIC;", "postgres"),
        ("REVOKE SELECT ON vendor_payments FROM readonly_analyst;", "postgres"),
        ("COPY vendor_payments TO '/tmp/out.csv';", "postgres"),
        ("PRAGMA table_info(vendor_payments);", "sqlite"),
        ("ATTACH DATABASE 'other.db' AS other;", "sqlite"),
        ("SELECT * INTO backup_payments FROM vendor_payments LIMIT 10;", "postgres"),
        ("SELECT * FROM vendor_payments LIMIT 10 FOR UPDATE;", "postgres"),
    ],
)
def test_modification_and_admin_statements_rejected(sql: str, dialect: str) -> None:
    res = validate_sql(sql, dialect=dialect)
    assert not res.is_valid, f"Expected unsafe query to be blocked: {sql}"
    assert res.errors


# ---------------------------------------------------------------------------
# Multiple statements, comments, dollar-quotes, syntax errors (must FAIL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM vendor_payments LIMIT 5; DROP TABLE vendor_payments;",
        "SELECT * FROM vendor_payments LIMIT 5; SELECT * FROM vendor_payments LIMIT 5;",
        "SELECT * FROM vendor_payments LIMIT 5 -- trailing comment",
        "SELECT * /* hidden */ FROM vendor_payments LIMIT 5",
        "SELECT * FROM vendor_payments WHERE vendor_name = $$ABC$$ LIMIT 5",
        "SELECT * FROM vendor_payments LIMIT 5\x00",
        "SELECT FROM WHERE LIMIT ???",
        "",
        "   ",
    ],
)
def test_injection_hygiene_and_multi_statement_rejected(sql: str) -> None:
    res = validate_sql(sql, dialect="postgres")
    assert not res.is_valid, f"Expected query to be blocked: {sql!r}"


# ---------------------------------------------------------------------------
# Unauthorized tables, schemas, and unknown columns (must FAIL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql,dialect",
    [
        ("SELECT * FROM pg_shadow LIMIT 10;", "postgres"),
        ("SELECT * FROM pg_catalog.pg_tables LIMIT 10;", "postgres"),
        ("SELECT * FROM information_schema.columns LIMIT 10;", "postgres"),
        ("SELECT * FROM secret_schema.vendor_payments LIMIT 10;", "postgres"),
        ("SELECT * FROM sqlite_master LIMIT 10;", "sqlite"),
        ("SELECT * FROM other_db.vendor_payments LIMIT 10;", "sqlite"),
        ("SELECT * FROM employees LIMIT 10;", "postgres"),
        ("SELECT email FROM vendor_payments LIMIT 10;", "postgres"),
        ("SELECT password_hash FROM vendor_payments LIMIT 10;", "sqlite"),
        ("SELECT vp.nonexistent_col FROM vendor_payments AS vp LIMIT 10;", "postgres"),
        ("SELECT unknown_alias.amount FROM vendor_payments AS vp LIMIT 10;", "postgres"),
        ("SELECT 1 LIMIT 1;", "postgres"),
        (
            "SELECT vendor_name FROM vendor_payments LIMIT 5 "
            "UNION SELECT table_name FROM information_schema.tables LIMIT 5;",
            "postgres",
        ),
        (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 10) "
            "SELECT * FROM vendor_payments LIMIT 10;",
            "postgres",
        ),
    ],
)
def test_unapproved_tables_schemas_and_columns_rejected(sql: str, dialect: str) -> None:
    res = validate_sql(sql, dialect=dialect)
    assert not res.is_valid, f"Expected unauthorized query to be blocked: {sql}"


# ---------------------------------------------------------------------------
# LIMIT enforcement (must FAIL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM vendor_payments;",
        "SELECT * FROM vendor_payments LIMIT 0;",
        "SELECT * FROM vendor_payments LIMIT -5;",
        "SELECT * FROM vendor_payments LIMIT 101;",
        "SELECT * FROM vendor_payments LIMIT 10000;",
        "SELECT * FROM vendor_payments LIMIT ALL;",
        "SELECT * FROM vendor_payments LIMIT 10 OFFSET 99999;",
    ],
)
def test_limit_enforcement(sql: str) -> None:
    res = validate_sql(sql, dialect="postgres", max_limit=100)
    assert not res.is_valid, f"Expected LIMIT violation to be blocked: {sql}"


# ---------------------------------------------------------------------------
# Unsafe SQL functions (must FAIL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql,dialect",
    [
        ("SELECT pg_sleep(5) FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT pg_read_file('/etc/passwd') FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT current_user FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT version() FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT current_setting('is_superuser') FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT dblink('host=evil', 'SELECT 1') FROM vendor_payments LIMIT 1;", "postgres"),
        ("SELECT load_extension('evil') FROM vendor_payments LIMIT 1;", "sqlite"),
        ("SELECT sqlite_version() FROM vendor_payments LIMIT 1;", "sqlite"),
        ("SELECT randomblob(10000000) FROM vendor_payments LIMIT 1;", "sqlite"),
        ("SELECT my_custom_udf(amount) FROM vendor_payments LIMIT 1;", "postgres"),
    ],
)
def test_unsafe_and_unapproved_functions_rejected(sql: str, dialect: str) -> None:
    res = validate_sql(sql, dialect=dialect)
    assert not res.is_valid, f"Expected unsafe function query to be blocked: {sql}"
