"""Day 14 - OpsPilot LangGraph Agent with 3 Tools, Interrupt, and Visible State Trace.

Workflow Graph (built with LangGraph `StateGraph`):

    START
      |
      v
    agent  <------------------.
      |                       |
      +-- (tool_calls) --> tools  (executes rag_search, ticket_lookup, calculator)
      |
      +-- (pending_action) --> human_approval  [LangGraph interrupt() pause]
      |                           |
      |                           +-- (approved) --> create_ticket --> END
      |                           +-- (rejected) --> reject_action --> END
      |
      +-- (final answer / clarifying question) --> END

Key features:
- Uses LangGraph `StateGraph`, `MemorySaver` checkpointer, `interrupt()`, and `Command(resume=...)`.
- Connects exactly 3 tools from `tools.py`: `rag_search`, `ticket_lookup`, `calculator`.
- Reuses Day 10/11/13 grounded RAG pipeline and Day 2 sample tickets (read-only).
- Prints a clear, step-by-step `[TRACE]` in the terminal for every node, edge, and tool call.
- Uses `GROQ_API_KEY` (preferred, matching Day 10/11/13) or `OPENAI_API_KEY` when set.
  If no API key is configured, runs transparently in `local-fallback` planner mode
  so the full LangGraph loop, real tools, interrupts, and state trace work out of the box.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from tools import (
    ALL_TOOLS,
    TOOLS_BY_NAME,
    create_ticket_record,
    get_all_tickets,
)

DAY14_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY14_DIR.parent

# Load environment variables from repo root or day14/.env (never logs secret values)
load_dotenv(REPO_ROOT / ".env")
load_dotenv(DAY14_DIR / ".env")

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are OpsPilot, a helpful and grounded operations assistant.

You have access to exactly 3 tools:
1. `rag_search`: Search the company knowledge base (employee handbook, university handbook, safety manual). Always cite sources as `[source, page]`.
2. `ticket_lookup`: Look up support tickets from sample ticket data by ID, customer name, priority, service type, or 'all'.
3. `calculator`: Safely evaluate arithmetic expressions.

Rules:
- Use tools whenever a question needs document facts, ticket details, or calculations.
- You may call multiple tools in sequence to answer combined questions.
- If a user query is too vague or missing key details (like ticket ID, topic, or numbers), ask a short clarifying question instead of guessing.
- Never invent ticket IDs, policy facts, or citations.
- Ticket creation is a sensitive action handled by the human-approval workflow.
"""

# ==============================================================================
# 1. Agent State Definition
# ==============================================================================
class OpsPilotState(TypedDict):
    """Shared state passed between every node in the LangGraph workflow."""

    messages: Annotated[List[AnyMessage], add_messages]
    user_query: str
    trace: List[str]
    step_count: int
    pending_action: Optional[Dict[str, Any]]
    approval_status: Optional[str]  # "approved" | "rejected" | None
    approval_note: Optional[str]
    created_ticket: Optional[Dict[str, Any]]
    final_answer: str


# ==============================================================================
# 2. LLM Setup (Optional Groq / OpenAI, with transparent local fallback)
# ==============================================================================
def get_agent_mode() -> str:
    """Return which planner mode is active based on environment variables."""
    if os.getenv("GROQ_API_KEY"):
        model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return f"groq-llm ({model})"
    if os.getenv("OPENAI_API_KEY"):
        model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        return f"openai-llm ({model})"
    return "local-fallback (no GROQ_API_KEY or OPENAI_API_KEY set)"


def _build_llm_with_tools():
    """Build a LangChain chat model bound to the 3 OpsPilot tools, if configured."""
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
            model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            temperature=0.0,
        )
        return llm.bind_tools(ALL_TOOLS)

    if openai_key:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            api_key=openai_key,
            model=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            temperature=0.0,
        )
        return llm.bind_tools(ALL_TOOLS)

    return None


# ==============================================================================
# 3. Intent & Parameter Helpers (Used by Sensitive-Action Gate & Local Planner)
# ==============================================================================
_CREATE_TICKET_PATTERN = re.compile(
    r"\b(?:create|open|raise|submit|log|file|make)\b.{0,60}\bticket\b",
    flags=re.IGNORECASE,
)

_RAG_KEYWORDS = {
    "handbook",
    "policy",
    "hopeful",
    "horizons",
    "review",
    "reviewed",
    "board",
    "ceo",
    "orientation",
    "acknowledgement",
    "vision",
    "core values",
    "christ",
    "graduate",
    "attributes",
    "library",
    "borrow",
    "book",
    "books",
    "loan",
    "fine",
    "late",
    "renew",
    "photocopy",
    "scanning",
    "semester",
    "trimester",
    "mba",
    "mse",
    "ese",
    "exam",
    "examination",
    "attendance",
    "passing",
    "marks",
    "confidential",
    "confidentiality",
    "icc",
    "wcmb",
    "montana",
    "safety",
    "workers",
    "compensation",
    "leave",
    "dress code",
    "manual",
    "rule",
    "rules",
    "policy",
    "timing",
    "timings",
}

_TICKET_SERVICE_TYPES = ("repair", "maintenance", "cleaning", "installation")
_TICKET_PRIORITIES = ("high", "medium", "low")


def detect_ticket_creation_request(text: str) -> Optional[Dict[str, str]]:
    """Detect whether the user is asking to create a new ticket (sensitive action)."""
    if not _CREATE_TICKET_PATTERN.search(text or ""):
        return None

    lowered = text.lower()

    # Priority extraction
    priority = "medium"
    for p in _TICKET_PRIORITIES:
        if re.search(rf"\b{p}\b", lowered):
            priority = p
            break

    # Service type extraction
    service_type = "repair"
    for s in _TICKET_SERVICE_TYPES:
        if re.search(rf"\b{s}\b", lowered):
            service_type = s
            break

    # Customer name extraction (e.g. "for Meera about ...")
    customer_name = "Unassigned"
    name_match = re.search(
        r"\bfor\s+([A-Z][a-zA-Z]+)(?:\s+about|\s+regarding|\s+for|\s+with|[.,]|$)",
        text,
    )
    if name_match:
        candidate = name_match.group(1)
        if candidate.lower() not in {"a", "an", "the", "my", "this", "high", "medium", "low"}:
            customer_name = candidate

    # Issue summary extraction (e.g. "about a broken AC unit")
    summary_match = re.search(
        r"\b(?:about|regarding|for issue|issue:?|problem:?)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    issue_summary = summary_match.group(1).strip(" .") if summary_match else text.strip()

    return {
        "action": "create_ticket",
        "customer_name": customer_name,
        "service_type": service_type,
        "priority": priority,
        "issue_summary": issue_summary,
    }


def _extract_math_expression(text: str) -> Optional[str]:
    """Extract a clean arithmetic expression from a user query, if present."""
    # Pattern 1: "X% of Y"
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if pct_match:
        pct, base = pct_match.group(1), pct_match.group(2)
        return f"({pct} / 100) * {base}"

    # Pattern 2: explicit arithmetic expression containing at least one operator
    normalized = text.replace("×", "*").replace("÷", "/")
    candidates = re.findall(r"[\(\)\d\s\+\-\*/%\.]{3,}", normalized)
    for cand in candidates:
        expr = cand.strip()
        # Require at least 2 numbers and an arithmetic operator (avoid matching dates like 2026-11-24)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", expr):
            continue
        if re.search(r"[\+\-\*/%]", expr) and len(re.findall(r"\d+(?:\.\d+)?", expr)) >= 2:
            # Avoid stray leading/trailing operators
            expr = expr.strip(" +-*/%")
            if expr and re.search(r"[\+\-\*/%]", expr):
                return expr
    return None


def _extract_ticket_query(text: str) -> Optional[str]:
    """Return a search string for `ticket_lookup` if the query asks about tickets."""
    lowered = text.lower()
    existing_names = {t.get("customer_name", "").lower() for t in get_all_tickets() if t.get("customer_name")}

    id_match = re.search(r"\bT\d+\b", text, flags=re.IGNORECASE)
    if id_match:
        return id_match.group(0).upper()

    mentions_ticket = bool(re.search(r"\btickets?\b", lowered))
    has_priority = next((p for p in _TICKET_PRIORITIES if re.search(rf"\b{p}\b", lowered)), None)
    has_service = next((s for s in _TICKET_SERVICE_TYPES if re.search(rf"\b{s}\b", lowered)), None)
    has_name = next((n for n in existing_names if n and re.search(rf"\b{re.escape(n)}\b", lowered)), None)

    if has_priority and has_service and mentions_ticket:
        return f"{has_priority} {has_service}"
    if has_priority and mentions_ticket:
        return has_priority
    if has_service and mentions_ticket:
        return has_service
    if has_name and (mentions_ticket or "status" in lowered or "check" in lowered or "look" in lowered):
        return has_name.capitalize()
    if mentions_ticket and any(w in lowered for w in ("all", "list", "show", "how many", "count", "summary")):
        return "all"
    if has_name and not _has_rag_intent(text):
        return has_name.capitalize()
    return None


def _has_rag_intent(text: str) -> bool:
    """Check whether the query asks about knowledge base documents/policies."""
    lowered = text.lower()
    # Use word boundaries so substrings like "late" in "calculate" do not match.
    return any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in _RAG_KEYWORDS)


def _is_ambiguous_query(text: str) -> bool:
    """Detect underspecified queries where the agent should ask for clarification."""
    cleaned = (text or "").strip()
    lowered = cleaned.lower()
    if not cleaned:
        return True

    # Very vague references with no ID, numbers, or topic
    vague_phrases = (
        "check it",
        "check that",
        "fix it",
        "do that",
        "help me",
        "what about my ticket",
        "status of my ticket",
        "my ticket",
        "calculate the fine",
        "calculate the fee",
        "calculate the cost",
        "calculate it",
        "calculate that",
        "search the document",
        "tell me the policy",
        "what is the policy",
    )
    if lowered in {"help", "hi", "hello", "hey", "status", "check", "calculate", "search"}:
        return True
    if any(phrase in lowered for phrase in vague_phrases):
        # Not ambiguous if the user actually supplied a ticket ID, specific number, or topic word
        has_id = bool(re.search(r"\bT\d+\b", cleaned, flags=re.IGNORECASE))
        has_expr = _extract_math_expression(cleaned) is not None
        has_specific_kb = any(
            k in lowered for k in ("library", "handbook", "hopeful", "christ", "attendance", "mse", "wcmb", "photocopy", "icc")
        )
        if not (has_id or has_expr or has_specific_kb):
            return True
    return False


def _get_current_turn_tool_messages(messages: List[AnyMessage]) -> List[ToolMessage]:
    """Return only ToolMessages produced after the latest HumanMessage."""
    recent: List[ToolMessage] = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage):
            recent.append(msg)
    recent.reverse()
    return recent


def _parse_tool_json(msg: ToolMessage) -> Dict[str, Any]:
    """Safely parse JSON returned by one of our 3 tools."""
    try:
        return json.loads(msg.content) if isinstance(msg.content, str) else dict(msg.content)
    except Exception:
        return {"tool": msg.name, "status": "raw", "raw": str(msg.content)}


def _plan_next_tool_call(
    user_query: str,
    tool_results: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    """Local-fallback planner: decide which tool(s) to call next.

    Supports both single-tool calls and genuine multi-step chaining where the
    second tool uses output from the first tool (e.g. RAG fine rate -> calculator,
    or ticket count -> calculator).
    """
    called_names = {r.get("tool") for r in tool_results}
    rag_done = "rag_search" in called_names
    ticket_done = "ticket_lookup" in called_names
    calc_done = "calculator" in called_names

    lowered = user_query.lower()
    calls: List[Dict[str, Any]] = []

    ticket_query = _extract_ticket_query(user_query)
    rag_needed = _has_rag_intent(user_query)
    explicit_expr = _extract_math_expression(user_query)

    # First-pass tool selection
    if not tool_results:
        if ticket_query:
            calls.append(
                {
                    "name": "ticket_lookup",
                    "args": {"query": ticket_query},
                    "id": f"call_ticket_{uuid.uuid4().hex[:8]}",
                }
            )
        if rag_needed:
            calls.append(
                {
                    "name": "rag_search",
                    "args": {"query": user_query},
                    "id": f"call_rag_{uuid.uuid4().hex[:8]}",
                }
            )
        if explicit_expr and not ticket_query:
            calls.append(
                {
                    "name": "calculator",
                    "args": {"expression": explicit_expr},
                    "id": f"call_calc_{uuid.uuid4().hex[:8]}",
                }
            )
        elif explicit_expr and ticket_query:
            # Chain calculator on the next step to clearly show multi-step looping!
            pass
        return calls or None

    # Second-pass chained tool calls (using outputs returned by Step 1!)
    if not calc_done:
        if explicit_expr:
            return [
                {
                    "name": "calculator",
                    "args": {"expression": explicit_expr},
                    "id": f"call_calc_{uuid.uuid4().hex[:8]}",
                }
            ]

        # Dynamic chain 1: RAG found "Rs. <rate> per day" + user asked for "<N> days"
        if rag_done and ("cost" in lowered or "fine" in lowered or "how much" in lowered or "total" in lowered):
            days_match = re.search(r"(\d+)\s*days?", lowered)
            rag_res = next((r for r in tool_results if r.get("tool") == "rag_search"), {})
            rag_text = rag_res.get("answer", "")
            rate_match = re.search(r"(?:rs\.?|inr)\s*(\d+(?:\.\d+)?)", rag_text, flags=re.IGNORECASE)
            if days_match and rate_match:
                days = days_match.group(1)
                rate = rate_match.group(1)
                return [
                    {
                        "name": "calculator",
                        "args": {"expression": f"{rate} * {days}"},
                        "id": f"call_calc_{uuid.uuid4().hex[:8]}",
                    }
                ]

        # Dynamic chain 2: ticket_lookup found match_count + user asked "if each costs <N>"
        if ticket_done and ("each" in lowered or "per ticket" in lowered):
            cost_match = re.search(
                r"(?:costs?|cost|price|charge|fee|at)\s*(?:rs\.?|inr|\$)?\s*(\d+(?:\.\d+)?)",
                lowered,
            )
            ticket_res = next((r for r in tool_results if r.get("tool") == "ticket_lookup"), {})
            count = ticket_res.get("match_count")
            if cost_match and isinstance(count, int):
                unit_cost = cost_match.group(1)
                return [
                    {
                        "name": "calculator",
                        "args": {"expression": f"{count} * {unit_cost}"},
                        "id": f"call_calc_{uuid.uuid4().hex[:8]}",
                    }
                ]

    return None


def _synthesize_local_answer(
    user_query: str,
    tool_results: List[Dict[str, Any]],
) -> str:
    """Build a clear, strictly grounded final answer from executed tool outputs."""
    sections: List[str] = []

    for res in tool_results:
        tool_name = res.get("tool")

        if tool_name == "ticket_lookup":
            tickets = res.get("tickets", [])
            if not tickets:
                sections.append(
                    f"**Ticket Lookup (`{res.get('query', '')}`):** No matching tickets were found in OpsPilot records."
                )
            else:
                lines = [
                    f"**Ticket Lookup (`{res.get('query', '')}` — {res.get('match_count', len(tickets))} match(es)):**"
                ]
                for t in tickets:
                    lines.append(
                        f"- `{t.get('ticket_id')}` | Customer: {t.get('customer_name')} | "
                        f"Service: {t.get('service_type')} | Priority: {t.get('priority')} | "
                        f"Created: {t.get('created_date')}"
                    )
                sections.append("\n".join(lines))

        elif tool_name == "rag_search":
            status = res.get("status", "unknown")
            answer = (res.get("answer") or "").strip()
            citations = res.get("citations", [])
            if status == "error":
                sections.append(f"**Knowledge Base Search:** {res.get('message', 'Search error.')}")
            else:
                header = f"**Knowledge Base Search (status: `{status}`, pipeline: `{res.get('pipeline_mode', 'unknown')}`):**"
                body = answer if answer else "No relevant information found in the documents."
                if citations:
                    body += f"\nVerified Citations: {', '.join(citations)}"
                sections.append(f"{header}\n{body}")

        elif tool_name == "calculator":
            if res.get("status") == "ok":
                sections.append(
                    f"**Calculation:** `{res.get('expression')}` = **`{res.get('result')}`**"
                )
            else:
                sections.append(
                    f"**Calculation Error:** {res.get('message', 'Unable to evaluate expression.')}"
                )

    if not sections:
        return (
            "I could not determine the right tool for that request. "
            "Could you clarify whether you want to search the knowledge base, "
            "look up a ticket ID, run a calculation, or create a ticket?"
        )

    return "\n\n".join(sections)


def _log_trace(trace_list: List[str], message: str) -> None:
    """Append a trace entry and print it visibly to the terminal."""
    line = f"[TRACE] {message}"
    trace_list.append(line)
    print(line)


# ==============================================================================
# 4. Graph Nodes
# ==============================================================================
def agent_node(state: OpsPilotState) -> Dict[str, Any]:
    """Decision node: selects tools, requests approval, asks clarification, or answers."""
    step = state.get("step_count", 0) + 1
    trace = list(state.get("trace", []))
    user_query = state.get("user_query", "")
    mode = get_agent_mode()

    if step == 1:
        _log_trace(trace, f"START -> agent (step {step}, mode={mode})")
        _log_trace(trace, f"Node 'agent' | User query: {user_query!r}")
    else:
        _log_trace(trace, f"Node 'agent' | Re-entered after tool execution (step {step})")

    # 1. Always protect sensitive ticket creation with the human-approval interrupt
    if step == 1:
        ticket_action = detect_ticket_creation_request(user_query)
        if ticket_action is not None:
            _log_trace(
                trace,
                f"Decision: sensitive action detected -> queue human approval for {ticket_action}",
            )
            ai_msg = AIMessage(
                content=(
                    "Creating a support ticket is a sensitive action that requires human approval. "
                    f"Proposed ticket: {json.dumps(ticket_action)}"
                )
            )
            return {
                "messages": [ai_msg],
                "pending_action": ticket_action,
                "step_count": step,
                "trace": trace,
            }

    # 2. If an LLM API key is configured, let the real tool-calling model decide
    llm = _build_llm_with_tools()
    if llm is not None:
        llm_messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
        response: AIMessage = llm.invoke(llm_messages)
        if getattr(response, "tool_calls", None):
            calls_desc = ", ".join(
                f"{tc['name']}({tc['args']})" for tc in response.tool_calls
            )
            _log_trace(trace, f"Decision (LLM): call tool(s) -> {calls_desc}")
            return {
                "messages": [response],
                "step_count": step,
                "trace": trace,
            }
        final_text = (response.content or "").strip()
        _log_trace(trace, "Decision (LLM): return final answer")
        return {
            "messages": [response],
            "final_answer": final_text,
            "step_count": step,
            "trace": trace,
        }

    # 3. Transparent local-fallback planner (when no API key is configured)
    recent_tool_msgs = _get_current_turn_tool_messages(state["messages"])
    parsed_results = [_parse_tool_json(m) for m in recent_tool_msgs]

    # Ask for clarification on ambiguous queries BEFORE calling any tool
    if step == 1 and _is_ambiguous_query(user_query):
        clarification = (
            "Your request is a bit ambiguous, so I don't want to guess. "
            "Please share more details—for example:\n"
            "- A **ticket ID** (e.g., `T101`), customer name, priority, or service type for ticket lookup\n"
            "- A **specific policy/handbook topic** (e.g., library fine, attendance rule, handbook review)\n"
            "- **Numbers or an expression** (e.g., `6 * 5`) for a calculation\n"
            "- Or say **create a ticket** with customer name, service type, priority, and issue summary."
        )
        _log_trace(trace, "Decision: ambiguous query -> asking clarifying question (no tool called)")
        return {
            "messages": [AIMessage(content=clarification)],
            "final_answer": clarification,
            "step_count": step,
            "trace": trace,
        }

    # Plan tool call(s) (single or multi-step chain)
    next_calls = _plan_next_tool_call(user_query, parsed_results)
    if next_calls:
        calls_desc = ", ".join(f"{tc['name']}({tc['args']})" for tc in next_calls)
        _log_trace(trace, f"Decision: call tool(s) -> {calls_desc}")
        return {
            "messages": [AIMessage(content="", tool_calls=next_calls)],
            "step_count": step,
            "trace": trace,
        }

    # If no more tools are needed and we have tool outputs, synthesize grounded answer
    if parsed_results:
        final_text = _synthesize_local_answer(user_query, parsed_results)
        _log_trace(trace, "Decision: synthesize final answer from tool output(s)")
        return {
            "messages": [AIMessage(content=final_text)],
            "final_answer": final_text,
            "step_count": step,
            "trace": trace,
        }

    # Fallback: if query did not match tickets/math/ambiguity, search knowledge base first
    if step == 1:
        rag_call = [
            {
                "name": "rag_search",
                "args": {"query": user_query},
                "id": f"call_rag_{uuid.uuid4().hex[:8]}",
            }
        ]
        _log_trace(trace, f"Decision: fallback to rag_search({rag_call[0]['args']})")
        return {
            "messages": [AIMessage(content="", tool_calls=rag_call)],
            "step_count": step,
            "trace": trace,
        }

    final_text = _synthesize_local_answer(user_query, parsed_results)
    return {
        "messages": [AIMessage(content=final_text)],
        "final_answer": final_text,
        "step_count": step,
        "trace": trace,
    }


def tools_node(state: OpsPilotState) -> Dict[str, Any]:
    """Execute tool calls requested by the agent and print visible tool traces."""
    trace = list(state.get("trace", []))
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", []) or []

    tool_messages: List[ToolMessage] = []
    for call in tool_calls:
        name = call["name"]
        args = call.get("args", {})
        call_id = call.get("id", f"call_{uuid.uuid4().hex[:8]}")

        _log_trace(trace, f"Node 'tools' | Executing `{name}` with args={args}")
        tool_obj = TOOLS_BY_NAME.get(name)
        if tool_obj is None:
            output = json.dumps({"tool": name, "status": "error", "message": f"Unknown tool: {name}"})
            _log_trace(trace, f"Tool `{name}` FAILED (unknown tool)")
        else:
            output = tool_obj.invoke(args)
            try:
                parsed = json.loads(output)
                status = parsed.get("status", "ok")
            except Exception:
                status = "completed"
            _log_trace(trace, f"Tool `{name}` completed (status={status})")

        tool_messages.append(ToolMessage(content=str(output), name=name, tool_call_id=call_id))

    _log_trace(trace, "Router: tools -> agent")
    return {
        "messages": tool_messages,
        "trace": trace,
    }


def human_approval_node(state: OpsPilotState) -> Dict[str, Any]:
    """Pause execution using LangGraph's built-in `interrupt()` before creating a ticket.

    Note: In LangGraph, when resumed via `Command(resume=...)`, this node runs
    again from the top and `interrupt()` returns the human's decision payload.
    Keep everything above `interrupt()` free of side effects.
    """
    pending = state.get("pending_action") or {}
    trace = list(state.get("trace", []))

    print(
        f"[TRACE] Node 'human_approval' | At LangGraph interrupt() gate "
        f"(pauses on first run; replays on resume) | action={pending}"
    )

    # LangGraph pauses the graph here and saves state via MemorySaver.
    decision = interrupt(
        {
            "type": "human_approval_required",
            "message": "Approve creating this OpsPilot support ticket?",
            "proposed_action": pending,
        }
    )

    # Support either a dict {"approved": bool, "note": str} or a plain bool/string
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        note = str(decision.get("note", "")).strip()
    elif isinstance(decision, str):
        approved = decision.strip().lower() in {"yes", "y", "true", "approve", "approved"}
        note = decision.strip()
    else:
        approved = bool(decision)
        note = ""

    status = "approved" if approved else "rejected"
    _log_trace(trace, f"Node 'human_approval' | Resumed with decision={status} (note={note!r})")
    return {
        "approval_status": status,
        "approval_note": note,
        "trace": trace,
    }


def create_ticket_node(state: OpsPilotState) -> Dict[str, Any]:
    """Execute the sensitive ticket creation AFTER human approval."""
    trace = list(state.get("trace", []))
    pending = state.get("pending_action") or {}
    note = state.get("approval_note") or ""

    ticket = create_ticket_record(
        customer_name=pending.get("customer_name", "Unassigned"),
        service_type=pending.get("service_type", "repair"),
        priority=pending.get("priority", "medium"),
        issue_summary=pending.get("issue_summary", "Support request"),
    )
    _log_trace(trace, f"Node 'create_ticket' | Created ticket {ticket['ticket_id']} (in-memory session store)")

    msg = (
        f"Approved! Created new OpsPilot ticket **`{ticket['ticket_id']}`**:\n"
        f"- Customer: {ticket['customer_name']}\n"
        f"- Service Type: {ticket['service_type']}\n"
        f"- Priority: {ticket['priority']}\n"
        f"- Summary: {ticket['issue_summary']}\n"
        f"- Created Date: {ticket['created_date']}"
    )
    if note:
        msg += f"\n- Approval Note: {note}"

    _log_trace(trace, "Router: create_ticket -> END")
    return {
        "created_ticket": ticket,
        "pending_action": None,
        "messages": [AIMessage(content=msg)],
        "final_answer": msg,
        "trace": trace,
    }


def reject_action_node(state: OpsPilotState) -> Dict[str, Any]:
    """Safely stop the sensitive action when the human rejects approval."""
    trace = list(state.get("trace", []))
    pending = state.get("pending_action") or {}
    note = state.get("approval_note") or ""

    _log_trace(trace, "Node 'reject_action' | Ticket creation cancelled by human reviewer")
    msg = (
        "Ticket creation was **rejected** by the reviewer. No ticket was created.\n"
        f"- Cancelled Request: customer={pending.get('customer_name')}, "
        f"service={pending.get('service_type')}, priority={pending.get('priority')}"
    )
    if note:
        msg += f"\n- Reviewer Note: {note}"

    _log_trace(trace, "Router: reject_action -> END")
    return {
        "created_ticket": None,
        "pending_action": None,
        "messages": [AIMessage(content=msg)],
        "final_answer": msg,
        "trace": trace,
    }


# ==============================================================================
# 5. Conditional Routers (Edges)
# ==============================================================================
def route_after_agent(
    state: OpsPilotState,
) -> Literal["tools", "human_approval", "end"]:
    """Decide where to go after the `agent` node runs."""
    if state.get("pending_action"):
        print("[TRACE] Router: agent -> human_approval")
        return "human_approval"

    last_message = state["messages"][-1] if state.get("messages") else None
    if last_message is not None and getattr(last_message, "tool_calls", None):
        print("[TRACE] Router: agent -> tools")
        return "tools"

    print("[TRACE] Router: agent -> END")
    return "end"


def route_after_approval(
    state: OpsPilotState,
) -> Literal["create_ticket", "reject_action"]:
    """Branch based on the human reviewer's decision."""
    if state.get("approval_status") == "approved":
        print("[TRACE] Router: human_approval -> create_ticket")
        return "create_ticket"
    print("[TRACE] Router: human_approval -> reject_action")
    return "reject_action"


# ==============================================================================
# 6. Build & Compile the LangGraph StateGraph
# ==============================================================================
def build_graph(checkpointer: Optional[MemorySaver] = None):
    """Construct and compile the OpsPilot LangGraph workflow."""
    graph = StateGraph(OpsPilotState)

    # Register nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("create_ticket", create_ticket_node)
    graph.add_node("reject_action", reject_action_node)

    # Define edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "human_approval": "human_approval",
            "end": END,
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "create_ticket": "create_ticket",
            "reject_action": "reject_action",
        },
    )
    graph.add_edge("create_ticket", END)
    graph.add_edge("reject_action", END)

    # MemorySaver is required so LangGraph can persist paused state at interrupt()
    memory = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=memory)


# ==============================================================================
# 7. Convenience Runners (used by CLI and `run_conversations.py`)
# ==============================================================================
def run_turn(
    app,
    user_query: str,
    thread_id: str,
) -> Dict[str, Any]:
    """Start a conversation turn and return the LangGraph result (may contain `__interrupt__`)."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: OpsPilotState = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "trace": [],
        "step_count": 0,
        "pending_action": None,
        "approval_status": None,
        "approval_note": None,
        "created_ticket": None,
        "final_answer": "",
    }
    return app.invoke(initial_state, config=config)


def resume_turn(
    app,
    thread_id: str,
    approved: bool,
    note: str = "",
) -> Dict[str, Any]:
    """Resume a paused graph after LangGraph's `interrupt()`."""
    config = {"configurable": {"thread_id": thread_id}}
    print(f"[TRACE] Resuming graph with Command(resume={{'approved': {approved}, 'note': {note!r}}})")
    return app.invoke(
        Command(resume={"approved": approved, "note": note}),
        config=config,
    )


def _print_interrupt_and_handle(
    app,
    result: Dict[str, Any],
    thread_id: str,
    auto_decision: Optional[bool] = None,
) -> Dict[str, Any]:
    """Display interrupt payload, collect approval decision, and resume graph."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return result

    payload = interrupts[0].value
    print("\n--- HUMAN APPROVAL INTERRUPT ---")
    print(json.dumps(payload, indent=2))

    if auto_decision is None:
        raw = input("\nApprove this action? (yes/no): ").strip().lower()
        approved = raw in {"yes", "y", "approve", "approved"}
        note = input("Optional note (press Enter to skip): ").strip()
    else:
        approved = auto_decision
        note = "Auto-approved via CLI flag" if approved else "Auto-rejected via CLI flag"

    print("--------------------------------\n")
    return resume_turn(app, thread_id=thread_id, approved=approved, note=note)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 14 OpsPilot LangGraph Agent with 3 tools, interrupt, and state trace."
    )
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    parser.add_argument("--approve", action="store_true", help="Auto-approve any human-approval interrupt.")
    parser.add_argument("--reject", action="store_true", help="Auto-reject any human-approval interrupt.")
    args = parser.parse_args()

    auto_decision: Optional[bool] = None
    if args.approve and not args.reject:
        auto_decision = True
    elif args.reject and not args.approve:
        auto_decision = False

    app = build_graph()
    print("=" * 70)
    print("OpsPilot LangGraph Agent (Day 14)")
    print(f"Planner Mode : {get_agent_mode()}")
    print(f"Bound Tools  : {[t.name for t in ALL_TOOLS]}")
    print("=" * 70)

    if args.query:
        thread_id = f"cli-{uuid.uuid4().hex[:8]}"
        result = run_turn(app, args.query, thread_id=thread_id)
        result = _print_interrupt_and_handle(app, result, thread_id, auto_decision=auto_decision)
        print("\nFINAL ANSWER:\n" + result.get("final_answer", ""))
        return

    print("\nType a question for OpsPilot (or 'exit' to quit).")
    thread_id = f"interactive-{uuid.uuid4().hex[:8]}"
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting.")
            break
        if not user_input:
            continue
        print()
        result = run_turn(app, user_input, thread_id=thread_id)
        result = _print_interrupt_and_handle(app, result, thread_id, auto_decision=auto_decision)
        print("\nOpsPilot:\n" + result.get("final_answer", ""))


if __name__ == "__main__":
    main()
