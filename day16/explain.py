"""Day 16 - Result Formatting and Grounded SQL Explanation.

Formats query results in readable tables and generates concise, plain-English
explanations derived directly from the validated `sqlglot` AST and actual result
row count (never hallucinates data).
"""

from __future__ import annotations

from typing import List

import sqlglot
from sqlglot import exp
from tabulate import tabulate

from db import QueryResult


def format_results(result: QueryResult) -> str:
    """Format a `QueryResult` into a readable table or clear status message."""
    if not result.success:
        return f"Query could not be executed: {result.error or 'Unknown database error.'}"

    if result.row_count == 0:
        return "No matching records were found for this query (0 rows returned)."

    return tabulate(
        result.rows,
        headers=result.columns,
        tablefmt="github",
        floatfmt=".2f",
    )


def explain_sql(question: str, sql: str, result: QueryResult, dialect: str = "sqlite") -> str:
    """Produce a concise, accurate explanation of how the validated SQL answers the question."""
    if not result.success:
        return (
            "The query passed validation, but execution did not succeed "
            f"({result.error or 'database error'})."
        )

    try:
        ast = sqlglot.parse_one(sql, read=dialect.lower())
    except Exception:
        return (
            f"Executed the validated read-only SQL query against `vendor_payments` "
            f"and returned {result.row_count} row(s)."
        )

    parts: List[str] = []

    # Selected fields / aggregations
    select_exprs = [e.sql(dialect=dialect.lower()) for e in getattr(ast, "expressions", [])]
    if select_exprs == ["*"]:
        selected_desc = "all columns"
    else:
        selected_desc = ", ".join(f"`{e}`" for e in select_exprs[:5])
        if len(select_exprs) > 5:
            selected_desc += f", and {len(select_exprs) - 5} more column(s)"

    tables = sorted({t.name for t in ast.find_all(exp.Table) if t.name})
    table_desc = ", ".join(f"`{t}`" for t in tables) if tables else "the approved table"

    parts.append(f"This query retrieves {selected_desc} from {table_desc}")

    # WHERE clause
    where_node = ast.args.get("where")
    if where_node is not None and where_node.this is not None:
        parts.append(f"filtered by `{where_node.this.sql(dialect=dialect.lower())}`")

    # GROUP BY clause
    group_node = ast.args.get("group")
    if group_node is not None and group_node.expressions:
        grp = ", ".join(f"`{g.sql(dialect=dialect.lower())}`" for g in group_node.expressions)
        parts.append(f"grouped by {grp}")

    # HAVING clause
    having_node = ast.args.get("having")
    if having_node is not None and having_node.this is not None:
        parts.append(f"keeping groups where `{having_node.this.sql(dialect=dialect.lower())}`")

    # ORDER BY clause
    order_node = ast.args.get("order")
    if order_node is not None and order_node.expressions:
        ord_desc = ", ".join(f"`{o.sql(dialect=dialect.lower())}`" for o in order_node.expressions)
        parts.append(f"ordered by {ord_desc}")

    # LIMIT clause
    limit_node = ast.args.get("limit")
    if limit_node is not None and getattr(limit_node, "expression", None) is not None:
        parts.append(f"limited to at most {limit_node.expression.sql()} row(s)")

    summary = ", ".join(parts) + "."
    if result.row_count == 0:
        return f"{summary} It returned 0 matching rows, which indicates no records met the criteria."
    return f"{summary} It returned {result.row_count} row(s) on the read-only {result.backend} connection."
