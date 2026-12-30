"""Integration tests calling the live Day 19 MCP server over stdio."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_client import _extract_tool_payload
from mcp_server.tickets import get_ticket

DAY19_DIR = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = DAY19_DIR / "mcp_server" / "server.py"


def _server_params(db_path: Path) -> StdioServerParameters:
    env = dict(os.environ)
    env["TICKETS_DB_PATH"] = str(db_path)
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=env,
    )


def test_mcp_server_exposes_tools_and_resource(tmp_path: Path) -> None:
    async def run() -> None:
        async with stdio_client(_server_params(tmp_path / "tickets.db")) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools = await session.list_tools()
                tool_names = {t.name for t in tools.tools}
                assert "search_manuals" in tool_names
                assert "create_service_ticket" in tool_names

                resources = await session.list_resources()
                uris = {str(r.uri) for r in resources.resources}
                assert "manuals://catalog" in uris

                catalog_res = await session.read_resource("manuals://catalog")
                catalog_data = json.loads(catalog_res.contents[0].text)
                assert len(catalog_data["manuals"]) >= 3

    asyncio.run(run())


def test_mcp_server_search_and_ticket_tools_end_to_end(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"

    async def run() -> None:
        async with stdio_client(_server_params(db_file)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Valid manual search
                search_res = await session.call_tool(
                    "search_manuals", {"query": "VPN clock skew DNS", "max_results": 2}
                )
                search_payload = _extract_tool_payload(search_res)
                assert search_payload["result_count"] >= 1
                assert search_payload["results"][0]["source"] == "network_and_vpn_guide.md"

                # Invalid manual search returns structured error
                bad_search = await session.call_tool("search_manuals", {"query": "   "})
                bad_search_payload = _extract_tool_payload(bad_search)
                assert "error" in bad_search_payload
                assert bad_search_payload["result_count"] == 0

                # Valid ticket creation
                ticket_res = await session.call_tool(
                    "create_service_ticket",
                    {
                        "issue_description": "VPN fails with error VPN-403 on Windows laptop after MFA approval.",
                        "category": "network",
                        "priority": "high",
                        "requester": "Integration Test",
                    },
                )
                ticket_payload = _extract_tool_payload(ticket_res)
                assert ticket_payload["ticket_id"] == "SRV-0001"
                assert ticket_payload["status"] == "open"

                # Invalid ticket creation rejected cleanly
                bad_ticket = await session.call_tool(
                    "create_service_ticket",
                    {"issue_description": "short", "category": "invalid"},
                )
                bad_ticket_payload = _extract_tool_payload(bad_ticket)
                assert bad_ticket_payload["status"] == "rejected"
                assert bad_ticket_payload["ticket_id"] is None

    asyncio.run(run())

    stored = get_ticket("SRV-0001", db_path=db_file)
    assert stored is not None
    assert stored["category"] == "network"
    assert stored["priority"] == "high"
