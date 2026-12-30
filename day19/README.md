# Day 19 – MCP Tool Servers (OpsPilot)

**Signal:** Platform, OpsPilot  
**Artifact:** MCP server repo  
**Date:** Mon 14 Dec  

---

## 1. Day 19 Objective

Build a working **Model Context Protocol (MCP)** server using the official MCP Python SDK (`MCPServer` / `FastMCP`) that exposes:

- **`search_manuals`** — Searches local operations manuals and returns grounded, verbatim matching sections (never fabricates answers).
- **`create_service_ticket`** — Validates input and persists service tickets to a local SQLite database, returning a unique sequential ticket ID (`SRV-0001`, `SRV-0002`, ...) and confirmation.
- **`manuals://catalog`** — A read-only MCP resource listing all indexed manuals and their section headings.

Connect the server to an agent client (`agent_client.py`) over `stdio` so both tools can be discovered dynamically and invoked end-to-end.

---

## 2. What MCP Is

The **Model Context Protocol (MCP)** is an open standard that defines how AI applications (hosts/agents) discover and communicate with external data sources and capabilities (servers) over a uniform JSON-RPC protocol (`stdio` or Streamable HTTP).

Instead of writing custom tool wrappers for every LLM or framework, you build **one MCP server** and any MCP-compatible client—such as a custom Python agent, MCP Inspector, or desktop AI assistant—can discover its tools, read their JSON schemas, and invoke them safely.

> **SDK v2 Note:** In the official `mcp` Python SDK **v2.x** (installed in this environment as `mcp==2.4.1`), `FastMCP` was renamed to `MCPServer` (`from mcp.server.mcpserver import MCPServer`). `mcp_server/server.py` uses `MCPServer` and includes a clean fallback to `mcp.server.fastmcp.FastMCP` if run on `mcp<2`.

---

## 3. Tools vs Resources

| Aspect | MCP **Tools** | MCP **Resources** |
| :--- | :--- | :--- |
| **Purpose** | Perform actions, run computations, search, or trigger side effects | Expose read-only data/context that clients can inspect |
| **Controlled by** | Typically **model-controlled** (the agent decides when to call them) | Typically **application/user-controlled** (attached as context) |
| **Side effects** | Allowed (e.g., writing a ticket to SQLite) | Should be read-only and idempotent |
| **In this project** | `search_manuals`, `create_service_ticket` | `manuals://catalog` |

---

## 4. Architecture / Workflow

```text
+--------------------+     stdio (JSON-RPC)     +---------------------------+
|  agent_client.py   | <----------------------> |   mcp_server/server.py    |
|  (or MCP Inspector)|   list_tools / call_tool |   (OpsPilot MCP Server)   |
+--------------------+                          +---------------------------+
         |                                           |                |
         | Optional LLM (GROQ/OPENAI)                |                |
         | or local-fallback mode                    v                v
         v                                   manuals.py          tickets.py
   Prints trace &                          (sample_manuals/    (SQLite DB:
   final answer                             + optional day8/)   service_tickets.db)
```

1. The client launches `mcp_server/server.py` as a subprocess over `stdio`.
2. It calls `initialize()`, `list_tools()`, and `list_resources()` to discover capabilities dynamically.
3. For a user request, the agent calls `search_manuals` first to gather grounded guidance.
4. When a user asks to open/log/escalate a ticket, the agent calls `create_service_ticket`, which validates inputs and persists a row to SQLite.

---

## 5. Folder Structure

```text
day19/
├── mcp_server/
│   ├── __init__.py
│   ├── server.py         # MCP server exposing tools & resource (MCPServer / FastMCP)
│   ├── manuals.py        # Local Markdown manual loader & keyword relevance search
│   └── tickets.py        # Input validation & persistent SQLite ticket storage
├── sample_manuals/
│   ├── opspilot_troubleshooting.md
│   ├── network_and_vpn_guide.md
│   └── hardware_and_printer_manual.md
├── data/
│   └── .gitkeep          # Runtime location for service_tickets.db
├── tests/
│   ├── __init__.py
│   ├── test_manuals.py
│   ├── test_tickets.py
│   ├── test_mcp_server.py
│   └── test_agent_client.py
├── agent_client.py       # Agent client connecting to the MCP server over stdio
├── requirements.txt
├── .env.example
└── README.md
```

**Reusing existing repository files:** Previous days (`day1`–`day17`) are untouched. If you set `USE_DAY8_CHUNKS=true`, `search_manuals` also searches the repository's existing `day8/fixed_chunks.json` (531 parsed PDF chunks) in **read-only** mode. `agent_client.py` also follows the same `GROQ_API_KEY` / `OPENAI_API_KEY` + local fallback pattern used in Days 13, 14, and 16.

---

## 6. Installation

From the repository root, reuse the existing `day8/.venv` Python 3.12 virtual environment (already used by Days 13–14):

```powershell
# Activate the existing repo virtual environment
.\day8\.venv\Scripts\Activate.ps1

# Install Day 19 dependencies (official MCP Python SDK)
cd day19
pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` if you want to customize `TICKETS_DB_PATH`, enable `USE_DAY8_CHUNKS=true`, or provide `GROQ_API_KEY` / `OPENAI_API_KEY` for LLM-driven tool calling.

> **Never commit `.env` or API keys.**

---

## 7. Running the MCP Server

Start the MCP server over `stdio` (used by MCP clients and agents):

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day19
..\day8\.venv\Scripts\python.exe mcp_server\server.py
```

Because `stdio` waits for JSON-RPC messages on standard input, it will stay running silently until a client connects or you press `Ctrl+C`.

---

## 8. Testing with MCP Inspector

MCP Inspector provides a browser UI to interactively inspect tools, resources, schemas, and live call responses.

### Launch MCP Inspector

With Node.js installed (`node` / `npx`):

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day19
npx @modelcontextprotocol/inspector ..\day8\.venv\Scripts\python.exe mcp_server\server.py
```

Or using the MCP CLI helper:

```powershell
..\day8\.venv\Scripts\mcp.exe dev mcp_server\server.py
```

### Manual Steps in MCP Inspector

1. Open the URL printed in the terminal (typically `http://localhost:6274`).
2. Confirm **Transport** is set to `STDIO` and click **Connect**.
3. Open the **Resources** tab, click **List Resources**, and read `manuals://catalog` to verify the 3 sample manuals are indexed.
4. Open the **Tools** tab and click **List Tools**. You should see `search_manuals` and `create_service_ticket`.
5. **Test `search_manuals`:**
   - Valid input: `query = "VPN-403 connection failure"`, `max_results = 2` → returns matching section from `network_and_vpn_guide.md`.
   - Invalid input: `query = "   "` → returns structured error JSON (`"Search query cannot be empty or whitespace."`).
6. **Test `create_service_ticket`:**
   - Valid input: `issue_description = "Printer on floor 3 shows ERR-JAM-01 and stays offline."`, `category = "hardware"`, `priority = "high"`, `requester = "Inspector User"` → returns `ticket_id: "SRV-0001"` and confirmation.
   - Invalid input: `issue_description = "short"`, `category = "invalid"` → returns `status: "rejected"` with validation error.

---

## 9. Connecting to the Agent

Run `agent_client.py`, which spawns the MCP server over `stdio`, discovers both tools and the resource dynamically, and executes two real turns demonstrating both tools:

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day19
..\day8\.venv\Scripts\python.exe agent_client.py
```

You can also pass a custom prompt as an argument:

```powershell
..\day8\.venv\Scripts\python.exe agent_client.py "Office Wi-Fi drops packets on floor 2, please open a high priority ticket."
```

- When `GROQ_API_KEY` or `OPENAI_API_KEY` is set in `.env`, the agent uses an OpenAI-compatible tool-calling loop backed by the live MCP server.
- When no API key is set, the agent transparently runs in `local-fallback` mode while still calling the **real** `search_manuals` and `create_service_ticket` MCP tools over `stdio`.

---

## 10. Running Tests

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day19
..\day8\.venv\Scripts\python.exe -m pytest -v
```

Test coverage includes:
- `tests/test_manuals.py` — Valid queries, no-match (no fabrication), empty/punctuation/too-long queries, invalid `max_results`, optional read-only `day8/fixed_chunks.json` search.
- `tests/test_tickets.py` — Ticket persistence in SQLite, sequential ID generation, missing/short description, empty/invalid category, invalid priority.
- `tests/test_mcp_server.py` — Live MCP server subprocess over `stdio`, verifying tool/resource discovery, `manuals://catalog`, valid/invalid `search_manuals`, valid/invalid `create_service_ticket`, and persisted SQLite row.
- `tests/test_agent_client.py` — End-to-end agent workflow confirming both tools are discovered and invoked over `stdio`.

---

## 11. Example Tool Inputs and Outputs

### `search_manuals`

Input:
```json
{
  "query": "VPN-403 connection failure",
  "max_results": 2
}
```

Output (abbreviated):
```json
{
  "query": "VPN-403 connection failure",
  "result_count": 2,
  "total_matches": 3,
  "results": [
    {
      "source": "network_and_vpn_guide.md",
      "title": "Network & VPN Connectivity Guide",
      "section": "1. VPN Connection Failures",
      "origin": "day19_sample_manuals",
      "score": 8.0,
      "snippet": "If the corporate VPN client fails to connect or disconnects repeatedly:..."
    }
  ],
  "message": "Found 3 matching section(s)."
}
```

### `create_service_ticket`

Input:
```json
{
  "issue_description": "The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot.",
  "category": "hardware",
  "priority": "high",
  "requester": "OpsPilot Agent Demo"
}
```

Output:
```json
{
  "ticket_id": "SRV-0001",
  "status": "open",
  "category": "hardware",
  "priority": "high",
  "requester": "OpsPilot Agent Demo",
  "issue_description": "The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot.",
  "created_at": "2026-12-30T18:00:00+00:00",
  "confirmation": "Service ticket SRV-0001 created with priority 'high' in category 'hardware'."
}
```

### Sample `agent_client.py` Output

```text
Agent mode: local-fallback
Discovered MCP tools: ['search_manuals', 'create_service_ticket']
Discovered MCP resources: ['manuals://catalog']
======================================================================

[Turn 1] User: How do I troubleshoot a VPN-403 error when connecting to the corporate VPN?
  -> Tool call: search_manuals({'query': 'How do I troubleshoot a VPN-403 error when connecting to the corporate VPN?', 'max_results': 2})

[Turn 2] User: The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot. Please open a high priority service ticket.
  -> Tool call: search_manuals({'query': 'The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot. Please open a high priority service ticket.', 'max_results': 2})
  -> Tool call: create_service_ticket({'issue_description': 'The 3rd floor printer shows ERR-JAM-01 and is still offline after reboot. Please open a high priority service ticket.', 'category': 'hardware', 'priority': 'high', 'requester': 'OpsPilot Agent Demo'})

Ticket Created: Service ticket SRV-0001 created with priority 'high' in category 'hardware'.
```

---

## 12. What I Learned

- How MCP separates **tools** (model-invoked actions) from **resources** (read-only context) over a standard JSON-RPC protocol.
- How the official MCP Python SDK v2.x renamed `FastMCP` to `MCPServer`, and how to write clean, future-proof tool/resource registrations with clear descriptions and schemas.
- Why strict input validation, parameterized SQLite queries, and grounded retrieval (returning empty results instead of hallucinating) are essential for safe tool-calling agents.
- How to test MCP servers end-to-end as real `stdio` subprocesses using `ClientSession` and `stdio_client`, and how to inspect them visually with MCP Inspector.
