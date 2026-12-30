"""Day 19 - OpsPilot Agent Client connected to the MCP Server over stdio.

Follows the same environment convention as Days 13, 14, and 16:
- If `GROQ_API_KEY` or `OPENAI_API_KEY` is configured, uses an OpenAI-compatible
  LLM tool-calling loop backed by the live MCP server tools.
- Otherwise, transparently runs in deterministic local fallback mode while still
  discovering and invoking the REAL MCP server tools over stdio (`ClientSession`).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DAY19_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = DAY19_DIR / "mcp_server" / "server.py"

load_dotenv(DAY19_DIR / ".env")


def _extract_tool_payload(call_result: Any) -> Dict[str, Any]:
    """Extract a Python dict from an MCP CallToolResult across SDK v1 and v2."""
    structured = getattr(call_result, "structured_content", None) or getattr(
        call_result, "structuredContent", None
    )
    if isinstance(structured, dict):
        if "result" in structured and len(structured) == 1 and isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    for block in getattr(call_result, "content", []) or []:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"raw_text": text}

    return {"raw_result": str(call_result)}


def _get_llm_client() -> tuple[Optional[Any], Optional[str], str]:
    """Return `(client, model, mode_label)` if an API key is configured, else fallback."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if groq_key:
        try:
            from openai import OpenAI

            model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
            client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
            return client, model, f"groq:{model}"
        except Exception:
            pass

    if openai_key:
        try:
            from openai import OpenAI

            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
            client = OpenAI(api_key=openai_key)
            return client, model, f"openai:{model}"
        except Exception:
            pass

    return None, None, "local-fallback"


def _mcp_tools_to_openai_schema(tools: List[Any]) -> List[Dict[str, Any]]:
    """Convert discovered MCP tool definitions into OpenAI tool-calling schema."""
    schemas: List[Dict[str, Any]] = []
    for tool in tools:
        input_schema = getattr(tool, "input_schema", None) or getattr(
            tool, "inputSchema", {"type": "object", "properties": {}}
        )
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": input_schema,
                },
            }
        )
    return schemas


def _infer_category(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("vpn", "wifi", "wi-fi", "network", "dns", "internet", "packet")):
        return "network"
    if any(w in low for w in ("printer", "paper jam", "laptop", "desktop", "battery", "hardware", "screen")):
        return "hardware"
    if any(w in low for w in ("hvac", "temperature", "light", "conference room", "facilities", "leak")):
        return "facilities"
    if any(w in low for w in ("password", "lockout", "login", "access", "mfa", "403")):
        return "access"
    if any(w in low for w in ("software", "app", "crash", "bug", "install", "update")):
        return "software"
    return "other"


def _infer_priority(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("smoke", "fire", "hazard", "outage", "critical", "urgent", "emergency")):
        return "critical"
    if any(w in low for w in ("high", "blocked", "multiple users", "swelling", "overheating")):
        return "high"
    if any(w in low for w in ("low", "cosmetic", "minor", "routine")):
        return "low"
    return "medium"


async def _run_llm_turn(
    session: ClientSession,
    client: Any,
    model: str,
    tools: List[Any],
    user_request: str,
    max_steps: int = 4,
) -> Dict[str, Any]:
    """Execute an LLM tool-calling loop against the live MCP session."""
    openai_tools = _mcp_tools_to_openai_schema(tools)
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are OpsPilot, an academic and IT operations support assistant. "
                "Use `search_manuals` first to retrieve grounded troubleshooting guidance. "
                "Use `create_service_ticket` when the user asks to open a ticket or when "
                "an issue needs escalation. Never fabricate manual content or ticket IDs."
            ),
        },
        {"role": "user", "content": user_request},
    ]

    tool_calls_log: List[Dict[str, Any]] = []
    final_answer = ""

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=openai_tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            final_answer = msg.content or ""
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = await session.call_tool(tc.function.name, args)
            payload = _extract_tool_payload(result)
            tool_calls_log.append(
                {"tool": tc.function.name, "arguments": args, "result": payload}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(payload),
                }
            )

    return {
        "final_answer": final_answer,
        "tool_calls": tool_calls_log,
    }


async def _run_local_fallback_turn(
    session: ClientSession,
    user_request: str,
    create_ticket_if_requested: bool = True,
    requester: str = "OpsPilot Agent Demo",
) -> Dict[str, Any]:
    """Deterministic local orchestration calling the REAL MCP server tools over stdio."""
    tool_calls_log: List[Dict[str, Any]] = []

    search_args = {"query": user_request, "max_results": 2}
    search_result = await session.call_tool("search_manuals", search_args)
    search_payload = _extract_tool_payload(search_result)
    tool_calls_log.append(
        {"tool": "search_manuals", "arguments": search_args, "result": search_payload}
    )

    lines = [f"Manual search results for: \"{user_request}\""]
    matches = search_payload.get("results", [])
    if matches:
        for idx, item in enumerate(matches, start=1):
            lines.append(
                f"  {idx}. [{item['source']} | {item['section']}] (score {item['score']})\n"
                f"     {item['snippet'].splitlines()[0]}"
            )
    else:
        lines.append("  No matching manual sections found.")

    should_ticket = create_ticket_if_requested and any(
        kw in user_request.lower()
        for kw in ("ticket", "create", "open", "log", "report", "escalate", "still offline", "still failing")
    )
    if should_ticket:
        ticket_args = {
            "issue_description": user_request,
            "category": _infer_category(user_request),
            "priority": _infer_priority(user_request),
            "requester": requester,
        }
        ticket_result = await session.call_tool("create_service_ticket", ticket_args)
        ticket_payload = _extract_tool_payload(ticket_result)
        tool_calls_log.append(
            {
                "tool": "create_service_ticket",
                "arguments": ticket_args,
                "result": ticket_payload,
            }
        )
        if ticket_payload.get("ticket_id"):
            lines.append(f"\nTicket Created: {ticket_payload['confirmation']}")
        else:
            lines.append(f"\nTicket Rejected: {ticket_payload.get('error', 'Unknown error')}")

    return {
        "final_answer": "\n".join(lines),
        "tool_calls": tool_calls_log,
    }


async def run_agent_workflow(
    user_requests: List[str],
    db_path: Optional[Path] = None,
    force_local: bool = False,
) -> Dict[str, Any]:
    """Connect to the OpsPilot MCP server over stdio and process user requests."""
    server_env = dict(os.environ)
    if db_path is not None:
        server_env["TICKETS_DB_PATH"] = str(db_path)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=server_env,
    )

    llm_client, llm_model, mode_label = (
        (None, None, "local-fallback") if force_local else _get_llm_client()
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools_response = await session.list_tools()
            discovered_tools = list(tools_response.tools)
            resources_response = await session.list_resources()
            discovered_resources = [str(r.uri) for r in resources_response.resources]

            turns: List[Dict[str, Any]] = []
            for req in user_requests:
                if llm_client is not None and llm_model is not None:
                    outcome = await _run_llm_turn(
                        session=session,
                        client=llm_client,
                        model=llm_model,
                        tools=discovered_tools,
                        user_request=req,
                    )
                else:
                    outcome = await _run_local_fallback_turn(
                        session=session,
                        user_request=req,
                    )
                turns.append({"request": req, **outcome})

    return {
        "mode": mode_label,
        "tools": [t.name for t in discovered_tools],
        "resources": discovered_resources,
        "turns": turns,
    }


def main() -> None:
    """Run an interactive-free demo showing both MCP tools invoked via the agent."""
    demo_requests = [
        "How do I troubleshoot a VPN-403 error when connecting to the corporate VPN?",
        "The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot. Please open a high priority service ticket.",
    ]

    if len(sys.argv) > 1:
        demo_requests = [" ".join(sys.argv[1:])]

    summary = asyncio.run(run_agent_workflow(demo_requests))
    print(f"Agent mode: {summary['mode']}")
    print(f"Discovered MCP tools: {summary['tools']}")
    print(f"Discovered MCP resources: {summary['resources']}")
    print("=" * 70)

    for idx, turn in enumerate(summary["turns"], start=1):
        print(f"\n[Turn {idx}] User: {turn['request']}")
        for call in turn["tool_calls"]:
            print(f"  -> Tool call: {call['tool']}({call['arguments']})")
        print(f"\nAssistant:\n{turn['final_answer']}")
        print("-" * 70)


if __name__ == "__main__":
    main()
