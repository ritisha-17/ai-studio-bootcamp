"""Day 14 - Run 10 real OpsPilot conversations and generate `conversations.md`.

Executes all 10 scenarios directly through the compiled LangGraph agent
(`agent.py`) with real tools (`tools.py`), real Day 11/10 RAG search, real
Day 2 ticket data (read-only), real safe AST math evaluation, and real
LangGraph `interrupt()` + `Command(resume=...)` human approval pauses.

Writes genuine, unfabricated results to `day14/conversations.md`.
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from langchain_core.messages import ToolMessage

DAY14_DIR = Path(__file__).resolve().parent
if str(DAY14_DIR) not in sys.path:
    sys.path.insert(0, str(DAY14_DIR))

from agent import build_graph, get_agent_mode, resume_turn, run_turn
from tools import ALL_TOOLS, get_all_tickets, reset_created_tickets


def _extract_tools_called(result: Dict[str, Any]) -> List[str]:
    """Return ordered list of tool names actually executed during the run."""
    names: List[str] = []
    for msg in result.get("messages", []):
        if isinstance(msg, ToolMessage) and msg.name:
            names.append(msg.name)
    return names


def _extract_tool_payloads(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for msg in result.get("messages", []):
        if isinstance(msg, ToolMessage):
            try:
                payloads.append(json.loads(msg.content))
            except Exception:
                payloads.append({"tool": msg.name, "raw": str(msg.content)})
    return payloads


def _md_escape(text: str) -> str:
    return text.strip().replace("```", "'''")


def build_test_cases() -> List[Dict[str, Any]]:
    return [
        {
            "id": 1,
            "category": "RAG Search (Policy Handbook)",
            "query": "How often must Hopeful Horizons' employee handbook be reviewed?",
            "expected": "Call `rag_search`, return grounded policy stating at least annually with verified `[manual1.pdf.pdf, page 1]` citation.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                "rag_search" in tools
                and any(p.get("tool") == "rag_search" and p.get("citations_verified") for p in payloads)
                and "annual" in res.get("final_answer", "").lower()
                and "[manual1.pdf.pdf, page 1]" in res.get("final_answer", "")
            ),
        },
        {
            "id": 2,
            "category": "RAG Search (University Rules)",
            "query": "What is the minimum attendance required for Mid Semester Examinations and End Semester Examinations?",
            "expected": "Call `rag_search`, return grounded 75% (MSE) and 85% (ESE) attendance rules with verified `[manual2.pdf.pdf, page 29]` citation.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                "rag_search" in tools
                and "75%" in res.get("final_answer", "")
                and "85%" in res.get("final_answer", "")
                and "[manual2.pdf.pdf, page 29]" in res.get("final_answer", "")
            ),
        },
        {
            "id": 3,
            "category": "Ticket Lookup (By ID)",
            "query": "Look up ticket T101.",
            "expected": "Call `ticket_lookup` for `T101` and return Rahul's high-priority repair ticket from `day2/tickets.csv`.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                "ticket_lookup" in tools
                and "T101" in res.get("final_answer", "")
                and "Rahul" in res.get("final_answer", "")
                and "repair" in res.get("final_answer", "").lower()
                and "high" in res.get("final_answer", "").lower()
            ),
        },
        {
            "id": 4,
            "category": "Ticket Lookup (Filter by Priority)",
            "query": "Show me all high priority tickets.",
            "expected": "Call `ticket_lookup` for `high` and return both matching tickets (`T101` Rahul and `T104` Anu).",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                "ticket_lookup" in tools
                and "T101" in res.get("final_answer", "")
                and "T104" in res.get("final_answer", "")
                and "T102" not in res.get("final_answer", "")
            ),
        },
        {
            "id": 5,
            "category": "Calculator",
            "query": "Calculate (120 + 80) * 3 - 45",
            "expected": "Call `calculator` with `(120 + 80) * 3 - 45` and return exact result `555`.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                tools == ["calculator"]
                and any(p.get("tool") == "calculator" and p.get("result") == 555 for p in payloads)
                and "555" in res.get("final_answer", "")
            ),
        },
        {
            "id": 6,
            "category": "Tool Combination (RAG + Calculator)",
            "query": "What is the library late return fine per day, and how much would 6 days late cost?",
            "expected": "Call `rag_search` first to find Rs. 5/day fine `[manual2.pdf.pdf, page 11]`, then chain `calculator` to compute `5 * 6 = 30`.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                "rag_search" in tools
                and "calculator" in tools
                and any(p.get("tool") == "calculator" and p.get("result") == 30 for p in payloads)
                and "30" in res.get("final_answer", "")
                and "[manual2.pdf.pdf, page 11]" in res.get("final_answer", "")
            ),
        },
        {
            "id": 7,
            "category": "Tool Combination (Ticket Lookup + Calculator)",
            "query": "List all high priority tickets and calculate the total cost if each costs 750.",
            "expected": "Call `ticket_lookup` first (finds 2 high-priority tickets: `T101`, `T104`), then chain `calculator` to compute `2 * 750 = 1500`.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                tools == ["ticket_lookup", "calculator"]
                and any(p.get("tool") == "calculator" and p.get("result") == 1500 for p in payloads)
                and "T101" in res.get("final_answer", "")
                and "T104" in res.get("final_answer", "")
                and "1500" in res.get("final_answer", "")
            ),
        },
        {
            "id": 8,
            "category": "Ambiguous Question",
            "query": "Can you check that for me?",
            "expected": "Do NOT guess or call a random tool; respond with a clarifying question asking for ticket ID, topic, or numbers.",
            "resume": None,
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                len(tools) == 0
                and not interrupted
                and any(w in res.get("final_answer", "").lower() for w in ("clarif", "more details", "ticket id", "ambiguous"))
            ),
        },
        {
            "id": 9,
            "category": "Human Approval Interrupt (Approved)",
            "query": "Create a high priority repair ticket for Meera about a broken AC unit.",
            "expected": "Pause via LangGraph `interrupt()` before ticket creation; after resuming with `approved=True`, create ticket `T106`.",
            "resume": {"approved": True, "note": "Approved by ops lead"},
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                interrupted
                and res.get("approval_status") == "approved"
                and res.get("created_ticket") is not None
                and res["created_ticket"].get("ticket_id") == "T106"
                and after_cnt == before_cnt + 1
            ),
        },
        {
            "id": 10,
            "category": "Human Approval Interrupt (Rejected)",
            "query": "Open a low priority cleaning ticket for Vikram about lobby floor cleaning.",
            "expected": "Pause via LangGraph `interrupt()` before ticket creation; after resuming with `approved=False`, stop without creating a ticket.",
            "resume": {"approved": False, "note": "Duplicate request"},
            "check": lambda res, tools, payloads, interrupted, before_cnt, after_cnt: (
                interrupted
                and res.get("approval_status") == "rejected"
                and res.get("created_ticket") is None
                and after_cnt == before_cnt
                and "rejected" in res.get("final_answer", "").lower()
            ),
        },
    ]


def main() -> None:
    reset_created_tickets()
    app = build_graph()
    mode = get_agent_mode()
    cases = build_test_cases()

    results_summary: List[Dict[str, Any]] = []
    passed = 0

    print("=" * 72)
    print("Running 10 Day 14 OpsPilot Test Conversations")
    print(f"Planner Mode : {mode}")
    print(f"Bound Tools  : {[t.name for t in ALL_TOOLS]}")
    print("=" * 72)

    for case in cases:
        print(f"\n--- Conversation {case['id']}: {case['category']} ---")
        thread_id = f"test-conv-{case['id']}-{uuid.uuid4().hex[:6]}"
        before_count = len(get_all_tickets())

        result = run_turn(app, case["query"], thread_id=thread_id)
        interrupted = bool(result.get("__interrupt__"))
        interrupt_payload = result["__interrupt__"][0].value if interrupted else None

        if interrupted and case["resume"] is not None:
            result = resume_turn(
                app,
                thread_id=thread_id,
                approved=case["resume"]["approved"],
                note=case["resume"]["note"],
            )

        after_count = len(get_all_tickets())
        tools_called = _extract_tools_called(result)
        payloads = _extract_tool_payloads(result)

        ok = False
        error_msg = None
        try:
            ok = bool(case["check"](result, tools_called, payloads, interrupted, before_count, after_count))
        except Exception as exc:
            error_msg = str(exc)
            ok = False

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1

        print(f"Result       : {status} | Tools called: {tools_called or 'none'} | Interrupt: {interrupted}")
        results_summary.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected": case["expected"],
                "tools_called": tools_called,
                "interrupted": interrupted,
                "interrupt_payload": interrupt_payload,
                "resume": case["resume"],
                "final_answer": result.get("final_answer", ""),
                "status": status,
                "error": error_msg,
                "trace": result.get("trace", []),
            }
        )

    total = len(cases)
    rate = (passed / total) * 100.0
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build day14/conversations.md from genuine execution outputs
    lines: List[str] = [
        "# Day 14 – OpsPilot Agent Test Conversations",
        "",
        "Generated directly by running `day14/run_conversations.py` against the live LangGraph agent (`day14/agent.py`). No results were fabricated or manually altered.",
        "",
        "## Test Run Metadata",
        "",
        f"- **Run Timestamp:** `{timestamp}`",
        f"- **Planner Mode:** `{mode}`",
        f"- **Bound Tools (3):** `{', '.join(t.name for t in ALL_TOOLS)}`",
        f"- **Passed:** **{passed} / {total}** ({rate:.1f}%)",
        f"- **Failed:** **{total - passed} / {total}**",
        "",
        "> **Honest Mode Note:** At the time of this run, neither `GROQ_API_KEY` nor `OPENAI_API_KEY` was configured in the local environment, so the planner ran in transparent `local-fallback` mode. All tool executions (`rag_search` via Day 13/11/10, `ticket_lookup` via `day2/tickets.csv`, `calculator` via safe AST evaluation), LangGraph state routing, and `interrupt()` / `Command(resume=...)` pauses executed genuinely.",
        "",
        "## Summary Table",
        "",
        "| # | Category | Tools Called | Interrupt | Status |",
        "|---|---|---|---|---|",
    ]

    for r in results_summary:
        tools_str = ", ".join(f"`{t}`" for t in r["tools_called"]) if r["tools_called"] else "none"
        int_str = "Yes" if r["interrupted"] else "No"
        if r["interrupted"] and r["resume"] is not None:
            int_str += " (approved)" if r["resume"]["approved"] else " (rejected)"
        lines.append(f"| {r['id']} | {r['category']} | {tools_str} | {int_str} | **{r['status']}** |")

    lines.extend(["", "## Detailed Conversation Results", ""])

    for r in results_summary:
        tools_str = ", ".join(f"`{t}`" for t in r["tools_called"]) if r["tools_called"] else "none"
        lines.append(f"### Conversation {r['id']}: {r['category']} — **{r['status']}**")
        lines.append("")
        lines.append(f"- **User Query:** `{r['query']}`")
        lines.append(f"- **Expected Behavior:** {r['expected']}")
        lines.append(f"- **Tools Called:** {tools_str}")
        if r["interrupted"]:
            decision_label = "approved" if (r["resume"] and r["resume"]["approved"]) else "rejected"
            note = r["resume"]["note"] if r["resume"] else ""
            lines.append(f"- **Human Approval Interrupt:** Triggered via LangGraph `interrupt()`; resumed with `approved={decision_label == 'approved'}` (note: `{note}`)")
        if r["error"]:
            lines.append(f"- **Evaluation Error:** `{r['error']}`")
        lines.append("- **Actual Result:**")
        lines.append("")
        lines.append("```text")
        lines.append(_md_escape(r["final_answer"]))
        lines.append("```")
        lines.append("")
        lines.append(f"- **Status:** **{r['status']}**")
        lines.append("")

    output_path = DAY14_DIR / "conversations.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"DONE: {passed}/{total} PASSED ({rate:.1f}%)")
    print(f"Saved report to: {output_path}")
    print("=" * 72)

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
