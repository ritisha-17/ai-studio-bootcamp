# Day 14 – OpsPilot LangGraph Agent

Build a **LangGraph** state-graph agent for **OpsPilot** with **3 bound tools**, a **tool-calling loop**, a **human-approval interrupt** before sensitive ticket creation, a **visible terminal state trace**, and **10 genuinely executed test conversations** recorded in `conversations.md`.

No previous day folders (`day2`–`day13`) were modified or deleted.

---

## Architecture & Reused Components

Rather than duplicating RAG or ticket logic, Day 14 reuses the repository's existing components directly (read-only):

- **Day 13 RAG Service (`day13/app/rag_service.py`):** imported by `day14/tools.py` via `rag_manager`, which lazily loads:
  - **Day 11 (`day11/improved_rag.py`):** default `ImprovedRAGPipeline` with hybrid Dense + Cross-Encoder list-safe extraction (`RAG_PIPELINE_MODE=improved`; set `baseline` to switch to Day 10).
  - **Day 10 (`day10/rag.py`, `day10/guardrails.py`):** prompt-injection blocking, Microsoft Presidio PII masking, calibrated refusal thresholds, and verified `[source, page]` citations.
  - **Day 9 & Day 8:** hybrid BM25 + dense embeddings + RRF + Cross-Encoder reranking over `day8/fixed_chunks.json`.
- **Day 2 Sample Tickets (`day2/tickets.csv`):** read-only ticket records (`T101`–`T105`: Rahul, Priya, Arun, Anu, Kiran). New tickets approved during a Day 14 session are stored **in memory only** (`CREATED_TICKETS` in `tools.py`), leaving `day2/tickets.csv` untouched.

---

## Files Created

| File | Purpose |
|---|---|
| `agent.py` | Compiled LangGraph `StateGraph` (`OpsPilotState`), 5 nodes, conditional routing, `MemorySaver` checkpointer, `interrupt()` / `Command(resume=...)`, visible `[TRACE]` output, optional Groq/OpenAI LLM tool-calling with transparent `local-fallback` planner, and interactive CLI. |
| `tools.py` | Defines the 3 LangChain tools (`rag_search`, `ticket_lookup`, `calculator`) plus safe in-memory ticket creation helpers used only after human approval. |
| `run_conversations.py` | Automated runner that executes all 10 test conversations through the live LangGraph agent and writes genuine results to `conversations.md`. |
| `conversations.md` | Real output, tool calls, interrupt details, and honest `PASS`/`FAIL` status for all 10 conversations. |
| `requirements.txt` | Minimal Day 14 dependencies (reuses `day8/.venv`). |
| `.env.example` | Safe environment variable template (`GROQ_API_KEY`, `OPENAI_API_KEY`, `RAG_PIPELINE_MODE`). Never commit real `.env`. |
| `README.md` | Setup, tools, graph flow, human-approval interrupt, execution, and test results. |

---

## The 3 Bound Tools (`ALL_TOOLS` in `tools.py`)

| Tool | Description | Source / Safety |
|---|---|---|
| `rag_search` | Searches company handbooks and safety manuals with verified `[source, page]` citations and guardrails. | Reuses `day13/app/rag_service.py` → Day 11/10 RAG pipeline over `day8/fixed_chunks.json`. |
| `ticket_lookup` | Looks up support tickets by ticket ID (`T101`), customer name (`Rahul`), priority (`high`/`medium`/`low`), service type (`repair`/`maintenance`/`cleaning`/`installation`), or `all`. | Reads `day2/tickets.csv` (read-only) + Day 14 in-memory session tickets. |
| `calculator` | Evaluates basic arithmetic expressions (`+`, `-`, `*`, `/`, `//`, `%`, `**`, parentheses). | Safe Python `ast` evaluator — **no bare `eval()`**, exponent magnitude capped, division-by-zero handled safely. |

---

## LangGraph State Flow

```mermaid
flowchart TD
    S([START]) --> A[agent]
    A -->|tool_calls present| T[tools]
    T -->|ToolMessage loop| A
    A -->|pending_action present| H["human_approval (interrupt)"]
    H -->|approved| C[create_ticket]
    H -->|rejected| R[reject_action]
    C --> E([END])
    R --> E
    A -->|final answer / clarifying question| E
```

### Nodes

1. **`agent`**: inspects the user query and current `ToolMessage` results; decides to call tool(s), queue a sensitive ticket-creation action, ask a clarifying question for ambiguous queries, or return the final grounded answer.
2. **`tools`**: executes the requested tool(s) from `ALL_TOOLS` (`rag_search`, `ticket_lookup`, `calculator`), prints `[TRACE]` lines, appends `ToolMessage` objects, and loops back to `agent` so multi-step tool chains work naturally.
3. **`human_approval`**: calls LangGraph's built-in `interrupt(...)` to pause execution and persist state via `MemorySaver`.
4. **`create_ticket`**: runs **only** when resumed with approval (`approved=True`), creates the next in-memory ticket (e.g., `T106`), and prints confirmation.
5. **`reject_action`**: runs when resumed with rejection (`approved=False`), cancels cleanly without creating any ticket, and returns a clear cancellation message.

---

## Human Approval Interrupt

Sensitive actions (requests to create/open/raise/submit/log a ticket) never execute automatically:

1. `agent` detects the ticket-creation intent, populates `pending_action`, and routes to `human_approval`.
2. `human_approval` calls `langgraph.types.interrupt({...})`, pausing the graph and storing the checkpoint in `MemorySaver`.
3. The CLI/caller displays the proposed ticket payload and asks the reviewer to approve or reject.
4. Execution resumes using `Command(resume={"approved": True/False, "note": "..."})`.
   - **Approved:** routes to `create_ticket` and creates the ticket (e.g. `T106`).
   - **Rejected:** routes to `reject_action` and stops without modifying any tickets.

> **Beginner note:** In LangGraph, resuming after `interrupt()` replays the `human_approval` node from the top and returns the resumed decision value from `interrupt()`. That is why the node prints its entry trace line twice during resume and keeps all code above `interrupt()` free of side effects.

---

## Setup

From the repository root using the existing `day8/.venv` (which already contains `langgraph 1.3.6`, `langchain-core`, `langchain-openai`, and the Day 8–13 RAG dependencies):

```powershell
# 1. (Optional) Verify/install Day 14 requirements
.\day8\.venv\Scripts\python.exe -m pip install -r day14\requirements.txt

# 2. (Optional) Configure an LLM API key via .env (never commit real .env!)
Copy-Item day14\.env.example day14\.env
# Edit day14\.env to set GROQ_API_KEY (matches Day 10/11/13) or OPENAI_API_KEY.
```

> **Environment variable behavior:**
> - If `GROQ_API_KEY` is set → uses Groq (`openai/gpt-oss-20b` by default) via `ChatOpenAI` with `.bind_tools(ALL_TOOLS)`.
> - Else if `OPENAI_API_KEY` is set → uses OpenAI (`gpt-4o-mini` by default) via `ChatOpenAI` with `.bind_tools(ALL_TOOLS)`.
> - Else → transparently runs in `local-fallback` planner mode so the LangGraph state graph, all 3 real tools, multi-step chaining, human-approval `interrupt()`, and `[TRACE]` output still work end-to-end without any hardcoded keys.

---

## Running the Agent

From the repository root:

```powershell
# Interactive CLI mode (prompts for approval on ticket creation)
.\day8\.venv\Scripts\python.exe day14\agent.py

# Single query examples
.\day8\.venv\Scripts\python.exe day14\agent.py --query "Look up ticket T101."
.\day8\.venv\Scripts\python.exe day14\agent.py --query "What is the library late return fine per day, and how much would 6 days late cost?"

# Demonstrate human-approval interrupt (non-interactive CLI flags)
.\day8\.venv\Scripts\python.exe day14\agent.py --query "Create a high priority repair ticket for Meera about a broken AC unit." --approve
.\day8\.venv\Scripts\python.exe day14\agent.py --query "Open a low priority cleaning ticket for Vikram about lobby floor cleaning." --reject
```

### Example Visible State Trace (Multi-Step Tool Chain)

```text
[TRACE] START -> agent (step 1, mode=local-fallback (no GROQ_API_KEY or OPENAI_API_KEY set))
[TRACE] Node 'agent' | User query: 'List all high priority tickets and calculate the total cost if each costs 750.'
[TRACE] Decision: call tool(s) -> ticket_lookup({'query': 'high'})
[TRACE] Router: agent -> tools
[TRACE] Node 'tools' | Executing `ticket_lookup` with args={'query': 'high'}
[TRACE] Tool `ticket_lookup` completed (status=found)
[TRACE] Router: tools -> agent
[TRACE] Node 'agent' | Re-entered after tool execution (step 2)
[TRACE] Decision: call tool(s) -> calculator({'expression': '2 * 750'})
[TRACE] Router: agent -> tools
[TRACE] Node 'tools' | Executing `calculator` with args={'expression': '2 * 750'}
[TRACE] Tool `calculator` completed (status=ok)
[TRACE] Router: tools -> agent
[TRACE] Node 'agent' | Re-entered after tool execution (step 3)
[TRACE] Decision: synthesize final answer from tool output(s)
[TRACE] Router: agent -> END
```

---

## Test Conversations & Results

Run all 10 sample conversations and regenerate `day14/conversations.md`:

```powershell
.\day8\.venv\Scripts\python.exe day14\run_conversations.py
```

### Genuine Verified Results (`conversations.md`)

- **Planner Mode During Run:** `local-fallback (no GROQ_API_KEY or OPENAI_API_KEY set)`
- **Total Conversations:** `10`
- **Passed:** **`10 / 10` (`100.0%`)**
- **Failed:** `0 / 10`

Coverage across the 10 conversations:

1. **RAG Search (Policy Handbook)** — `rag_search`, verified `[manual1.pdf.pdf, page 1]` citation (`PASS`)
2. **RAG Search (University Rules)** — `rag_search`, verified `[manual2.pdf.pdf, page 29]` citation (`PASS`)
3. **Ticket Lookup (By ID)** — `ticket_lookup` for `T101` (`PASS`)
4. **Ticket Lookup (Filter by Priority)** — `ticket_lookup` for `high` (`T101`, `T104`) (`PASS`)
5. **Calculator** — `calculator` only, `(120 + 80) * 3 - 45 = 555` (`PASS`)
6. **Tool Combination (RAG + Calculator)** — multi-step chain: `rag_search` finds Rs. 5/day fine → `calculator` computes `5 * 6 = 30` (`PASS`)
7. **Tool Combination (Ticket Lookup + Calculator)** — multi-step chain: `ticket_lookup` finds 2 high-priority tickets → `calculator` computes `2 * 750 = 1500` (`PASS`)
8. **Ambiguous Question** — no tool guessed, asks clarifying question (`PASS`)
9. **Human Approval Interrupt (Approved)** — `interrupt()` pauses, resumed `approved=True`, creates `T106` (`PASS`)
10. **Human Approval Interrupt (Rejected)** — `interrupt()` pauses, resumed `approved=False`, stops with no ticket created (`PASS`)

> **Bug Caught & Fixed During Testing:** On the initial test run, substring keyword matching in `_has_rag_intent` matched `"late"` inside `"calculate"`, causing unnecessary `rag_search` calls on Conversations 5 and 7. This was fixed by switching to regex word-boundary matching (`\b...\b`), tightening the test assertions to exact tool lists, and re-running all 10 conversations cleanly.

> **Limitation to Note:** Because no LLM API key (`GROQ_API_KEY` or `OPENAI_API_KEY`) was set in this environment, tool-calling was verified in `local-fallback` planner mode. Set `GROQ_API_KEY` or `OPENAI_API_KEY` in `day14/.env` to test live LLM tool selection with the exact same LangGraph graph and tools.
