
"""Day 16 - AST-Based SQL Safety Validator powered by sqlglot.

Design principle: fail-closed allowlisting.
All generated SQL must pass validate_sql() before database execution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional, Set

import sqlglot
from sqlglot import exp

from schema_prompt import APPROVED_SCHEMAS, APPROVED_TABLES, APPROVED_COLUMNS


DEFAULT_MAX_LIMIT = 100


@dataclass
class ValidationResult:
    """Structured SQL validation result."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    limit_value: Optional[int] = None
    tables_referenced: Set[str] = field(default_factory=set)
    normalized_sql: str = ""
    primary_error: Optional[str] = None


class SQLValidationError(ValueError):
    """Raised when SQL is rejected by the safety validator."""


ALLOWED_FUNCTIONS: FrozenSet[str] = frozenset({
    "sum",
    "avg",
    "count",
    "min",
    "max",
    "round",
    "abs",
    "lower",
    "upper",
    "trim",
    "coalesce",
    "nullif",
    "length",
    "substr",
    "substring",
    "replace",
    "date",
    "datetime",
    "strftime",
    "date_trunc",
    "timestamp_trunc",
    "extract",
})

BLOCKED_FUNCTIONS: FrozenSet[str] = frozenset({
    "pg_sleep",
    "pg_read_file",
    "pg_write_file",
    "pg_ls_dir",
    "dblink",
    "current_user",
    "current_setting",
    "version",
    "load_extension",
    "sqlite_version",
    "randomblob",
    "readfile",
    "writefile",
    "changes",
    "last_insert_rowid",
})

BLOCKED_AST_NAMES: FrozenSet[str] = frozenset({
    "insert",
    "update",
    "delete",
    "create",
    "drop",
    "alter",
    "truncate",
    "grant",
    "revoke",
    "command",
    "copy",
    "attach",
    "detach",
    "pragma",
    "transaction",
    "commit",
    "rollback",
})


def _fail(message: str) -> None:
    raise SQLValidationError(message)


def _check_input(sql: str) -> None:
    if not isinstance(sql, str) or not sql.strip():
        _fail("SQL must be a non-empty string.")

    if "\x00" in sql:
        _fail("Null bytes are forbidden.")

    if "--" in sql or "/*" in sql or "*/" in sql:
        _fail("SQL comments are forbidden.")

    if "$$" in sql:
        _fail("Dollar-quoted strings are forbidden.")


def _parse_sql(sql: str, dialect: str) -> exp.Expression:
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception as exc:
        _fail(f"SQL parsing failed: {exc}")

    statements = [s for s in statements if s is not None]

    if len(statements) != 1:
        _fail("Exactly one SQL statement is allowed.")

    return statements[0]


def _check_read_only(
    statement: exp.Expression,
    sql: str,
) -> None:
    if not isinstance(statement, exp.Select):
        _fail("Only SELECT statements are allowed.")

    for node in statement.walk():
        node_name = type(node).__name__.lower()

        if node_name in BLOCKED_AST_NAMES:
            _fail(f"Forbidden SQL operation: {node_name}")

    if statement.args.get("into") is not None:
        _fail("SELECT INTO is forbidden.")

    if statement.args.get("lock") is not None:
        _fail("FOR UPDATE and row-locking queries are forbidden.")

    if re.search(
        r"\bFOR\s+(UPDATE|SHARE|NO\s+KEY\s+UPDATE|KEY\s+SHARE)\b",
        sql,
        re.IGNORECASE,
    ):
        _fail("FOR UPDATE and row-locking queries are forbidden.")


def _get_cte_names(statement: exp.Expression) -> Set[str]:
    names = set()

    for cte in statement.find_all(exp.CTE):
        alias = cte.alias_or_name

        if alias:
            names.add(alias.lower())

    return names


def _check_tables(
    statement: exp.Expression,
    dialect: str,
) -> Set[str]:
    referenced = set()
    cte_names = _get_cte_names(statement)

    for table in statement.find_all(exp.Table):
        name = table.name.lower()
        schema = (table.db or "").lower()
        catalog = (table.catalog or "").lower()

        if name in cte_names:
            continue

        if name not in APPROVED_TABLES:
            _fail(f"Unapproved table: {name}")

        if catalog:
            _fail("Catalog-qualified tables are forbidden.")

        if schema:
            if dialect.lower() == "sqlite":
                _fail("Schema-qualified SQLite tables are forbidden.")

            if schema not in APPROVED_SCHEMAS:
                _fail(f"Unapproved schema: {schema}")

        referenced.add(name)

    if not referenced:
        _fail("Queries must read from an approved database table.")

    return referenced


def _check_recursive_cte(statement: exp.Expression) -> None:
    with_clause = statement.args.get("with")

    if with_clause is not None and with_clause.args.get("recursive"):
        _fail("Recursive CTEs are forbidden.")


def _check_functions(
    statement: exp.Expression,
    dialect: str,
) -> None:
    for func in statement.find_all(exp.Func):
        name = func.sql_name().lower()
        class_name = type(func).__name__.lower()

        # SQL logical operators are not executable functions.
        if class_name in {"and", "or", "not"}:
            continue

        if name in BLOCKED_FUNCTIONS:
            _fail(f"Blocked SQL function: {name}")

        # SQLite STRFTIME is translated by SQLGlot into internal AST nodes.
        if dialect.lower() == "sqlite" and class_name in {
            "timetostr",
            "tsordstotimestamp",
        }:
            continue

        if name not in ALLOWED_FUNCTIONS:
            _fail(f"Unapproved SQL function: {name}")


def _get_select_aliases(statement: exp.Expression) -> Set[str]:
    aliases = set()

    for select in statement.find_all(exp.Select):
        for projection in select.expressions:
            alias = projection.alias

            if alias:
                aliases.add(alias.lower())

    return aliases


def _get_table_aliases(statement: exp.Expression) -> dict:
    aliases = {}
    cte_names = _get_cte_names(statement)

    for table in statement.find_all(exp.Table):
        name = table.name.lower()

        if name in cte_names:
            continue

        alias = table.alias_or_name.lower()

        aliases[alias] = name
        aliases[name] = name

    return aliases


def _check_columns(statement: exp.Expression) -> None:
    aliases = _get_table_aliases(statement)
    cte_names = _get_cte_names(statement)
    select_aliases = _get_select_aliases(statement)

    approved = set()

    for columns in APPROVED_COLUMNS.values():
        approved.update(columns)

    for column in statement.find_all(exp.Column):
        column_name = column.name.lower()
        table_name = (column.table or "").lower()

        if table_name:
            resolved_table = aliases.get(table_name)

            if resolved_table is None:
                if table_name in cte_names:
                    continue

                _fail(f"Unknown table alias: {table_name}")

            allowed_columns = APPROVED_COLUMNS.get(
                resolved_table,
                frozenset(),
            )

            if column_name not in allowed_columns:
                _fail(
                    f"Unapproved column '{column_name}' "
                    f"on table '{resolved_table}'."
                )

        else:
            if (
                column_name not in approved
                and column_name not in select_aliases
            ):
                _fail(f"Unapproved or unknown column: {column_name}")


def _check_limit(
    statement: exp.Expression,
    require_limit: bool,
    max_limit: int,
) -> Optional[int]:
    limit = statement.args.get("limit")

    if limit is None:
        if require_limit:
            _fail("A LIMIT clause is mandatory.")

        return None

    expression = limit.expression

    if not isinstance(expression, exp.Literal):
        _fail("LIMIT must be a numeric literal.")

    if expression.is_string:
        _fail("LIMIT must be numeric.")

    try:
        value = int(expression.this)
    except (TypeError, ValueError):
        _fail("LIMIT must be a valid integer.")

    if value <= 0:
        _fail("LIMIT must be greater than zero.")

    if value > max_limit:
        _fail(f"LIMIT cannot exceed {max_limit}.")

    offset = statement.args.get("offset")

    if offset is not None:
        offset_expression = offset.expression

        if not isinstance(offset_expression, exp.Literal):
            _fail("OFFSET must be a numeric literal.")

        if offset_expression.is_string:
            _fail("OFFSET must be numeric.")

        try:
            offset_value = int(offset_expression.this)
        except (TypeError, ValueError):
            _fail("OFFSET must be a valid integer.")

        if offset_value < 0:
            _fail("OFFSET cannot be negative.")

        if offset_value > max_limit:
            _fail(f"OFFSET cannot exceed {max_limit}.")

    return value


def validate_sql(
    sql: str,
    dialect: str = "postgres",
    require_limit: bool = True,
    max_limit: int = DEFAULT_MAX_LIMIT,
) -> ValidationResult:
    """Validate SQL against the authoritative schema and safety rules."""

    errors = []
    limit_value = None
    tables_referenced = set()
    normalized_sql = ""

    try:
        _check_input(sql)

        if max_limit <= 0:
            _fail("max_limit must be greater than zero.")

        statement = _parse_sql(sql, dialect)

        _check_read_only(statement, sql)
        _check_recursive_cte(statement)

        tables_referenced = _check_tables(statement, dialect)
        _check_columns(statement)
        _check_functions(statement, dialect)

        limit_value = _check_limit(
            statement,
            require_limit=require_limit,
            max_limit=max_limit,
        )

        normalized_sql = statement.sql(dialect=dialect)

        return ValidationResult(
            is_valid=True,
            errors=[],
            limit_value=limit_value,
            tables_referenced=tables_referenced,
            normalized_sql=normalized_sql,
            primary_error=None,
        )

    except SQLValidationError as exc:
        errors.append(str(exc))

    except Exception as exc:
        errors.append(
            f"Unexpected validation error: "
            f"{type(exc).__name__}: {exc}"
        )

    return ValidationResult(
        is_valid=False,
        errors=errors,
        limit_value=limit_value,
        tables_referenced=tables_referenced,
        normalized_sql="",
        primary_error=errors[0] if errors else "SQL validation failed.",
    )
