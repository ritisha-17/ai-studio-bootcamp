"""End-to-end test for `agent_client.py` connecting to the MCP server."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_client import run_agent_workflow
from mcp_server.tickets import list_tickets


def test_agent_workflow_calls_both_mcp_tools(tmp_path: Path) -> None:
    db_file = tmp_path / "agent_tickets.db"
    requests = [
        "How do I fix a VPN-403 error?",
        "Printer on 3rd floor shows ERR-JAM-01 and is still offline. Please open a high priority ticket.",
    ]

    summary = asyncio.run(run_agent_workflow(requests, db_path=db_file, force_local=True))

    assert summary["mode"] == "local-fallback"
    assert "search_manuals" in summary["tools"]
    assert "create_service_ticket" in summary["tools"]
    assert "manuals://catalog" in summary["resources"]

    turn1_tools = [c["tool"] for c in summary["turns"][0]["tool_calls"]]
    assert turn1_tools == ["search_manuals"]

    turn2_tools = [c["tool"] for c in summary["turns"][1]["tool_calls"]]
    assert "search_manuals" in turn2_tools
    assert "create_service_ticket" in turn2_tools

    ticket_call = next(
        c for c in summary["turns"][1]["tool_calls"] if c["tool"] == "create_service_ticket"
    )
    assert ticket_call["result"]["ticket_id"] == "SRV-0001"
    assert ticket_call["result"]["category"] == "hardware"
    assert ticket_call["result"]["priority"] == "high"

    persisted = list_tickets(db_path=db_file)
    assert len(persisted) == 1
    assert persisted[0]["ticket_id"] == "SRV-0001"
