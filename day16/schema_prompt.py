"""Day 16 - Schema Registry and Schema-Aware Prompt Builder.

Defines the authoritative Day 3 database schema (`vendor_payments`) used by
both the LLM prompt builder (`schema_prompt.py`) and the AST SQL validator
(`sql_validator.py`) so allowed tables, columns, and types never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Tuple


@dataclass(frozen=True)
class ColumnSpec:
    """Metadata for a single approved database column."""

    name: str
    postgres_type: str
    sqlite_type: str
    nullable: bool
    description: str
    constraints: str = ""
    sample_values: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TableSpec:
    """Metadata for a single approved database table."""

    name: str
    schema: str
    description: str
    columns: Tuple[ColumnSpec, ...]
    relationships: str = "Single denormalized table (no foreign-key relationships in Day 3)."
    data_notes: str = ""


# Authoritative Day 3 schema derived directly from `day3/data/vendor_payments.csv`
# and `day3/queries.sql`.
VENDOR_PAYMENTS_TABLE = TableSpec(
    name="vendor_payments",
    schema="public",
    description="Records of vendor invoices and their payment status and amounts (Day 3 dataset).",
    columns=(
        ColumnSpec(
            name="vendor_id",
            postgres_type="INTEGER",
            sqlite_type="INTEGER",
            nullable=False,
            description="Numeric identifier assigned to the vendor payment record.",
            sample_values=("101", "102", "103"),
        ),
        ColumnSpec(
            name="vendor_name",
            postgres_type="VARCHAR(255)",
            sqlite_type="TEXT",
            nullable=False,
            description="Name of the vendor receiving payment.",
            sample_values=("ABC Traders", "XYZ Stores"),
        ),
        ColumnSpec(
            name="invoice_number",
            postgres_type="VARCHAR(50)",
            sqlite_type="TEXT",
            nullable=False,
            description="Unique invoice reference code.",
            constraints="PRIMARY KEY",
            sample_values=("INV001", "INV002", "INV003"),
        ),
        ColumnSpec(
            name="invoice_date",
            postgres_type="DATE",
            sqlite_type="TEXT (ISO-8601 YYYY-MM-DD)",
            nullable=False,
            description="Date when the invoice was issued.",
            sample_values=("2026-01-01", "2026-01-05", "2026-01-08"),
        ),
        ColumnSpec(
            name="payment_date",
            postgres_type="DATE",
            sqlite_type="TEXT (ISO-8601 YYYY-MM-DD)",
            nullable=False,
            description="Date when the payment was made or scheduled.",
            sample_values=("2026-01-10", "2026-01-20", "2026-01-15"),
        ),
        ColumnSpec(
            name="amount",
            postgres_type="NUMERIC(12, 2)",
            sqlite_type="REAL",
            nullable=False,
            description="Payment amount for the invoice.",
            constraints="CHECK (amount >= 0)",
            sample_values=("5000", "7500", "3000"),
        ),
        ColumnSpec(
            name="status",
            postgres_type="VARCHAR(20)",
            sqlite_type="TEXT",
            nullable=False,
            description="Current payment status of the invoice.",
            constraints="CHECK (status IN ('Paid', 'Pending'))",
            sample_values=("Paid", "Pending"),
        ),
    ),
    relationships="Single table (`vendor_payments`). No secondary tables or foreign keys exist in Day 3.",
    data_notes=(
        "In the Day 3 CSV (3 rows), `vendor_id` has 3 distinct values (101, 102, 103), "
        "whereas `vendor_name` has 2 distinct vendor names ('ABC Traders' appears with "
        "vendor_id 101 and 103; 'XYZ Stores' appears with vendor_id 102). "
        "Use `COUNT(DISTINCT vendor_id)` for distinct vendor IDs and `COUNT(DISTINCT vendor_name)` "
        "for distinct vendor names."
    ),
)

APPROVED_TABLE_SPECS: Dict[str, TableSpec] = {
    VENDOR_PAYMENTS_TABLE.name: VENDOR_PAYMENTS_TABLE,
}

# Shared allowlists consumed directly by sql_validator.py
APPROVED_SCHEMAS: FrozenSet[str] = frozenset({"public"})
APPROVED_TABLES: FrozenSet[str] = frozenset(APPROVED_TABLE_SPECS.keys())
APPROVED_COLUMNS: Dict[str, FrozenSet[str]] = {
    table_name: frozenset(col.name.lower() for col in spec.columns)
    for table_name, spec in APPROVED_TABLE_SPECS.items()
}


def get_schema_description(dialect: str = "postgres") -> str:
    """Render a clear, structured description of the approved schema for LLM prompts."""
    norm_dialect = dialect.lower()
    use_sqlite = norm_dialect == "sqlite"

    lines: List[str] = [
        f"Database Dialect: {'SQLite' if use_sqlite else 'PostgreSQL'}",
        "Approved Schema & Tables:",
    ]

    for table in APPROVED_TABLE_SPECS.values():
        qualified_name = table.name if use_sqlite else f"{table.schema}.{table.name} (or {table.name})"
        lines.append(f"\nTable: {qualified_name}")
        lines.append(f"Description: {table.description}")
        lines.append("Columns:")
        for col in table.columns:
            col_type = col.sqlite_type if use_sqlite else col.postgres_type
            null_flag = "NULL" if col.nullable else "NOT NULL"
            extra = f" [{col.constraints}]" if col.constraints else ""
            samples = f" | examples: {', '.join(col.sample_values)}" if col.sample_values else ""
            lines.append(f"  - {col.name} ({col_type}, {null_flag}){extra}: {col.description}{samples}")
        lines.append(f"Relationships: {table.relationships}")
        if table.data_notes:
            lines.append(f"Data Notes: {table.data_notes}")

    return "\n".join(lines)


def build_system_prompt(max_limit: int = 100, dialect: str = "postgres") -> str:
    """Build the strict schema-aware system prompt for Text-to-SQL generation."""
    norm_dialect = dialect.lower()
    date_tip = (
        "For monthly grouping in SQLite, use `STRFTIME('%Y-%m-01', payment_date)`."
        if norm_dialect == "sqlite"
        else "For monthly grouping in PostgreSQL, use `DATE_TRUNC('month', payment_date)`."
    )
    schema_text = get_schema_description(dialect=norm_dialect)

    return f"""You are a safe, schema-grounded Text-to-SQL assistant.

{schema_text}

STRICT RULES:
1. Generate a SINGLE read-only `SELECT` query only.
2. NEVER generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, REVOKE, PRAGMA, COPY, or multiple SQL statements.
3. Use ONLY the approved table `vendor_payments` and ONLY its exact 7 columns listed above.
4. NEVER invent, guess, or reference any other table, column, view, or system catalog (such as `pg_shadow`, `pg_catalog`, `information_schema`, or `sqlite_master`).
5. ALWAYS include an explicit `LIMIT` clause with a positive integer <= {max_limit}.
6. Do NOT include SQL comments (`--` or `/* ... */`), dollar-quoted strings, or unsafe functions (e.g., `pg_sleep`, `pg_read_file`, `load_extension`).
7. String values in `status` are case-sensitive: use `'Paid'` or `'Pending'`.
8. {date_tip}
9. If the user's question asks to modify/delete data, access unauthorized/system tables, or asks about fields that do not exist in `vendor_payments`, reply with ONLY:
   `REFUSED: <short reason>`
10. Otherwise, return ONLY the raw SQL query with no markdown fences and no extra commentary.
"""


def build_user_prompt(question: str) -> str:
    """Format the natural-language user question cleanly."""
    cleaned = (question or "").strip()
    return (
        "Translate the following natural-language question into a single safe "
        "read-only SQL query using only the approved schema.\n\n"
        f"Question: {cleaned}"
    )
