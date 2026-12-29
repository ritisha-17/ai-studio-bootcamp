"""Day 14 - OpsPilot Tools for LangGraph Agent.

Defines exactly 3 LangChain tools connected to the OpsPilot LangGraph agent:
  1. `rag_search`    - Searches the knowledge base by reusing Day 13's RAG service
                       (which wraps Day 11 ImprovedRAGPipeline / Day 10 RAGPipeline,
                       Day 8 fixed_chunks.json, Day 9 hybrid retrieval + reranking,
                       and Day 10 guardrails & verified citations).
  2. `ticket_lookup` - Looks up sample ticket records from `day2/tickets.csv`
                       (read-only) plus any tickets created during the current
                       Day 14 session (kept in memory so Day 2 is never modified).
  3. `calculator`    - Safely evaluates basic mathematical expressions using
                       Python's `ast` module (no bare `eval()`).

Also provides helper functions (`create_ticket_record`, `get_all_tickets`,
`reset_created_tickets`) used by the agent's human-approval execution node
after LangGraph's `interrupt()` is approved. These helpers are NOT registered
as extra LLM tools, keeping the agent strictly at 3 bound tools.
"""

from __future__ import annotations

import ast
import csv
import json
import operator
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.tools import tool

# Paths relative to repository root (previous day folders are read-only)
DAY14_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY14_DIR.parent
DAY13_DIR = REPO_ROOT / "day13"
DAY2_TICKETS_PATH = REPO_ROOT / "day2" / "tickets.csv"

# Ensure Day 13's `app.rag_service` can be imported from any working directory.
# Importing `day13/app/rag_service.py` automatically adds Day 10 and Day 11 too.
if str(DAY13_DIR) not in sys.path:
    sys.path.insert(0, str(DAY13_DIR))

# In-memory store for tickets created after human approval during a session.
# This keeps `day2/tickets.csv` completely untouched.
CREATED_TICKETS: List[Dict[str, str]] = []

# Allowed AST operators for safe math evaluation in `calculator`.
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def load_base_tickets() -> List[Dict[str, str]]:
    """Load sample tickets from Day 2's CSV file (read-only)."""
    if not DAY2_TICKETS_PATH.exists():
        return []
    with open(DAY2_TICKETS_PATH, "r", encoding="utf-8", newline="") as f:
        return [
            {k.strip(): v.strip() for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def get_all_tickets() -> List[Dict[str, str]]:
    """Return Day 2 sample tickets combined with session-created tickets."""
    return load_base_tickets() + list(CREATED_TICKETS)


def create_ticket_record(
    customer_name: str,
    service_type: str,
    priority: str,
    issue_summary: str,
) -> Dict[str, str]:
    """Create a new in-memory OpsPilot ticket after human approval.

    Note: Does NOT modify `day2/tickets.csv`. Generates the next ticket ID
    based on existing IDs (e.g. T105 -> T106).
    """
    existing = get_all_tickets()
    max_num = 100
    for ticket in existing:
        match = re.search(r"(\d+)", ticket.get("ticket_id", ""))
        if match:
            max_num = max(max_num, int(match.group(1)))

    new_ticket = {
        "ticket_id": f"T{max_num + 1}",
        "customer_name": customer_name.strip() or "Unassigned",
        "service_type": service_type.strip().lower() or "general",
        "priority": priority.strip().lower() or "medium",
        "created_date": date.today().isoformat(),
        "issue_summary": issue_summary.strip() or "Support request",
        "source": "day14_session",
    }
    CREATED_TICKETS.append(new_ticket)
    return new_ticket


def reset_created_tickets() -> None:
    """Clear in-memory session tickets (useful for repeatable test runs)."""
    CREATED_TICKETS.clear()


def _safe_eval_node(node: ast.AST) -> float:
    """Recursively evaluate a restricted AST arithmetic expression."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large (max magnitude 100).")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _safe_eval_node(node.operand)
        return float(_UNARY_OPS[type(node.op)](operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _format_number(value: float) -> Any:
    """Return an int when the float is mathematically a whole number."""
    if value.is_integer():
        return int(value)
    return round(value, 6)


# ==============================================================================
# Tool 1: rag_search (reuses Day 13 -> Day 11 / Day 10 RAG pipeline)
# ==============================================================================
@tool
def rag_search(query: str) -> str:
    """Search the OpsPilot knowledge base (company handbooks and safety manuals).

    Reuses the existing Day 13 RAG service wrapping Day 11 ImprovedRAGPipeline
    (or Day 10 RAGPipeline when RAG_PIPELINE_MODE=baseline) with Day 8 chunks,
    Day 9 hybrid retrieval + reranking, and Day 10 guardrails & citations.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return json.dumps(
            {
                "tool": "rag_search",
                "status": "error",
                "message": "Please provide a non-empty search query.",
            }
        )

    try:
        from app.rag_service import rag_manager

        pipeline = rag_manager.get_pipeline()
        result = pipeline.answer(clean_query)
        payload = {
            "tool": "rag_search",
            "query": clean_query,
            "pipeline_mode": rag_manager.loaded_mode,
            "status": result.get("status", "unknown"),
            "refused": result.get("refused", False),
            "blocked": result.get("blocked", False),
            "answer": result.get("answer", ""),
            "citations": result.get("citations", []),
            "citations_verified": result.get("citations_verified", False),
            "retrieval_scores": result.get("retrieval_scores", {}),
        }
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:  # pragma: no cover - defensive runtime safeguard
        return json.dumps(
            {
                "tool": "rag_search",
                "query": clean_query,
                "status": "error",
                "message": f"RAG search failed: {exc}",
            }
        )


# ==============================================================================
# Tool 2: ticket_lookup (reads Day 2 tickets.csv + Day 14 in-memory tickets)
# ==============================================================================
@tool
def ticket_lookup(query: str) -> str:
    """Look up support tickets by ticket ID (e.g. T101), customer name (e.g. Priya),
    priority (high/medium/low), service type (repair/maintenance/cleaning/installation),
    or 'all' to list every ticket.
    """
    tickets = get_all_tickets()
    raw = (query or "").strip()
    lowered = raw.lower()

    if not tickets:
        return json.dumps(
            {
                "tool": "ticket_lookup",
                "query": raw,
                "status": "not_found",
                "match_count": 0,
                "tickets": [],
                "message": f"No ticket data found at {DAY2_TICKETS_PATH}.",
            }
        )

    if not raw or lowered in {"all", "list", "all tickets", "summary", "tickets"}:
        matches = tickets
    else:
        # 1. Exact ticket ID match (e.g. T101, t104)
        id_match = re.search(r"\bT\d+\b", raw, flags=re.IGNORECASE)
        if id_match:
            target_id = id_match.group(0).upper()
            matches = [t for t in tickets if t.get("ticket_id", "").upper() == target_id]
        else:
            # 2. Match by priority, service type, customer name, or summary text
            matches = []
            tokens = [tok for tok in re.findall(r"[a-z0-9]+", lowered) if len(tok) >= 2]
            filter_words = {
                tok
                for tok in tokens
                if tok not in {"show", "find", "lookup", "look", "up", "get", "me", "the", "for", "ticket", "tickets", "status", "priority", "service", "all", "list", "with"}
            }
            for ticket in tickets:
                haystack = " ".join(str(v).lower() for v in ticket.values())
                if filter_words and all(word in haystack for word in filter_words):
                    matches.append(ticket)
                elif not filter_words and lowered in haystack:
                    matches.append(ticket)

    payload = {
        "tool": "ticket_lookup",
        "query": raw,
        "status": "found" if matches else "not_found",
        "match_count": len(matches),
        "tickets": matches,
        "source_file": "day2/tickets.csv (+ day14 session tickets)",
    }
    if not matches:
        payload["message"] = f"No tickets matched '{raw}'."
    return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# Tool 3: calculator (safe AST arithmetic evaluator)
# ==============================================================================
@tool
def calculator(expression: str) -> str:
    """Perform basic mathematical calculations safely (supports +, -, *, /, //, %, **, and parentheses).

    Example inputs: '6 * 5', '(120 + 80) / 4', '15 * 0.18'.
    """
    raw = (expression or "").strip()
    if not raw:
        return json.dumps(
            {
                "tool": "calculator",
                "status": "error",
                "message": "Please provide a mathematical expression to calculate.",
            }
        )

    # Normalize common math symbols (×, ÷) and strip stray currency/word tokens if simple
    cleaned = raw.replace("×", "*").replace("÷", "/").replace(",", "")
    if not re.fullmatch(r"[0-9\s\+\-\*/%\(\)\.]+", cleaned):
        return json.dumps(
            {
                "tool": "calculator",
                "expression": raw,
                "status": "error",
                "message": "Only basic numbers and arithmetic operators (+, -, *, /, //, %, **) are supported.",
            }
        )

    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _safe_eval_node(tree)
        return json.dumps(
            {
                "tool": "calculator",
                "expression": cleaned,
                "result": _format_number(value),
                "status": "ok",
            }
        )
    except ZeroDivisionError:
        return json.dumps(
            {
                "tool": "calculator",
                "expression": cleaned,
                "status": "error",
                "message": "Division by zero is not allowed.",
            }
        )
    except Exception as exc:
        return json.dumps(
            {
                "tool": "calculator",
                "expression": cleaned,
                "status": "error",
                "message": f"Invalid expression: {exc}",
            }
        )


# Exact list of 3 tools connected to the OpsPilot LangGraph agent.
ALL_TOOLS = [rag_search, ticket_lookup, calculator]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
