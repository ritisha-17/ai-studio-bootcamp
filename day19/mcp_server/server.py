"""Day 19 - OpsPilot MCP Server.

Exposes:
- Tool `search_manuals`: Grounded keyword search over local operations manuals.
- Tool `create_service_ticket`: Validated ticket creation persisted to SQLite.
- Resource `manuals://catalog`: Read-only JSON catalog of available manuals.

Compatibility:
- Uses `mcp.server.mcpserver.MCPServer` (official MCP Python SDK v2.x, where
  `FastMCP` was renamed to `MCPServer`).
- Automatically falls back to `mcp.server.fastmcp.FastMCP` if running on `mcp<2`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

# Ensure sibling imports work when invoked directly (`python mcp_server/server.py`)
# or via `mcp dev mcp_server/server.py`.
DAY19_DIR = Path(__file__).resolve().parent.parent
if str(DAY19_DIR) not in sys.path:
    sys.path.insert(0, str(DAY19_DIR))

load_dotenv(DAY19_DIR / ".env")

try:
    from mcp.server.mcpserver import MCPServer  # Official MCP Python SDK v2.x
except ImportError:  # pragma: no cover - v1.x compatibility fallback
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from mcp_server.manuals import list_manuals, search_manual_sections
from mcp_server.tickets import ALLOWED_CATEGORIES, ALLOWED_PRIORITIES, create_ticket

mcp = MCPServer(
    name="OpsPilot MCP Server",
    instructions=(
        "Use `search_manuals` to look up official troubleshooting steps and policies "
        "before escalating issues. When an issue requires technician follow-up or cannot "
        "be resolved with the manuals, use `create_service_ticket` to log a persistent "
        "service ticket in SQLite."
    ),
)


@mcp.tool(
    name="search_manuals",
    description=(
        "Search local OpsPilot operations, network/VPN, and hardware/printer manuals "
        "for relevant troubleshooting steps and policy guidance. Call this tool FIRST "
        "whenever a user asks how to fix an issue, checks SLA/priority rules, or needs "
        "documented procedures. Returns only real matching sections with source citations "
        "(never fabricates answers)."
    ),
)
def search_manuals(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Search available manuals and return grounded matching sections.

    Args:
        query: Non-empty search keywords or short question (e.g. 'VPN-403 error' or
            'printer paper jam offline').
        max_results: Maximum number of matching sections to return (1 to 10, default 3).
    """
    try:
        return search_manual_sections(query=query, max_results=max_results)
    except ValueError as exc:
        return {
            "error": str(exc),
            "query": query,
            "result_count": 0,
            "results": [],
        }


@mcp.tool(
    name="create_service_ticket",
    description=(
        "Create and persist a new OpsPilot service ticket in the local SQLite database. "
        "Use this tool when troubleshooting does not resolve an issue, a safety hazard is "
        "reported, or the user explicitly asks to open/log a support ticket. "
        f"Valid categories: {', '.join(ALLOWED_CATEGORIES)}. "
        f"Valid priorities: {', '.join(ALLOWED_PRIORITIES)}."
    ),
)
def create_service_ticket(
    issue_description: str,
    category: str,
    priority: str = "medium",
    requester: str = "",
) -> Dict[str, Any]:
    """Validate inputs and store a new service ticket in SQLite.

    Args:
        issue_description: Clear description of the problem (10-2000 characters).
        category: One of hardware, software, network, facilities, access, other.
        priority: One of low, medium, high, critical (defaults to medium).
        requester: Optional name or team reporting the issue.
    """
    try:
        return create_ticket(
            issue_description=issue_description,
            category=category,
            priority=priority,
            requester=requester,
        )
    except ValueError as exc:
        return {
            "error": str(exc),
            "ticket_id": None,
            "status": "rejected",
        }


@mcp.resource(
    "manuals://catalog",
    name="manual_catalog",
    description="Read-only JSON catalog listing all manuals indexed by this MCP server.",
    mime_type="application/json",
)
def manual_catalog() -> str:
    """Return a JSON summary of available manual files and their section headings."""
    return json.dumps({"manuals": list_manuals()}, indent=2)


def main() -> None:
    """Run the MCP server using stdio transport (default for MCP clients & agents)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
