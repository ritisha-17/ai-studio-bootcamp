# Day 14 – OpsPilot Agent Test Conversations

Generated directly by running `day14/run_conversations.py` against the live LangGraph agent (`day14/agent.py`). No results were fabricated or manually altered.

## Test Run Metadata

- **Run Timestamp:** `2026-12-29 12:58:25`
- **Planner Mode:** `local-fallback (no GROQ_API_KEY or OPENAI_API_KEY set)`
- **Bound Tools (3):** `rag_search, ticket_lookup, calculator`
- **Passed:** **10 / 10** (100.0%)
- **Failed:** **0 / 10**

> **Honest Mode Note:** At the time of this run, neither `GROQ_API_KEY` nor `OPENAI_API_KEY` was configured in the local environment, so the planner ran in transparent `local-fallback` mode. All tool executions (`rag_search` via Day 13/11/10, `ticket_lookup` via `day2/tickets.csv`, `calculator` via safe AST evaluation), LangGraph state routing, and `interrupt()` / `Command(resume=...)` pauses executed genuinely.

## Summary Table

| # | Category | Tools Called | Interrupt | Status |
|---|---|---|---|---|
| 1 | RAG Search (Policy Handbook) | `rag_search` | No | **PASS** |
| 2 | RAG Search (University Rules) | `rag_search` | No | **PASS** |
| 3 | Ticket Lookup (By ID) | `ticket_lookup` | No | **PASS** |
| 4 | Ticket Lookup (Filter by Priority) | `ticket_lookup` | No | **PASS** |
| 5 | Calculator | `calculator` | No | **PASS** |
| 6 | Tool Combination (RAG + Calculator) | `rag_search`, `calculator` | No | **PASS** |
| 7 | Tool Combination (Ticket Lookup + Calculator) | `ticket_lookup`, `calculator` | No | **PASS** |
| 8 | Ambiguous Question | none | No | **PASS** |
| 9 | Human Approval Interrupt (Approved) | none | Yes (approved) | **PASS** |
| 10 | Human Approval Interrupt (Rejected) | none | Yes (rejected) | **PASS** |

## Detailed Conversation Results

### Conversation 1: RAG Search (Policy Handbook) — **PASS**

- **User Query:** `How often must Hopeful Horizons' employee handbook be reviewed?`
- **Expected Behavior:** Call `rag_search`, return grounded policy stating at least annually with verified `[manual1.pdf.pdf, page 1]` citation.
- **Tools Called:** `rag_search`
- **Actual Result:**

```text
**Knowledge Base Search (status: `answered`, pipeline: `improved`):**
- Purpose: Hopeful Horizons (HH) has adopted the best practice of maintaining and providing an employee handbook for the organization’s employees. [manual1.pdf.pdf, page 1]
- At a minimum, the handbook shall be reviewed in its entirety at least annually. The Board of Director’s is responsible to approve all policies referenced in the employee handbook while [manual1.pdf.pdf, page 1]
Verified Citations: [manual1.pdf.pdf, page 1]
```

- **Status:** **PASS**

### Conversation 2: RAG Search (University Rules) — **PASS**

- **User Query:** `What is the minimum attendance required for Mid Semester Examinations and End Semester Examinations?`
- **Expected Behavior:** Call `rag_search`, return grounded 75% (MSE) and 85% (ESE) attendance rules with verified `[manual2.pdf.pdf, page 29]` citation.
- **Tools Called:** `rag_search`
- **Actual Result:**

```text
**Knowledge Base Search (status: `answered`, pipeline: `improved`):**
- Eligibility for End Semester Examination (ESE) | A minimum of 85% attendance is required to sit the End Semester Examination. [manual2.pdf.pdf, page 47]
- tendance Requirement Details Mid Semester/ Trimester Examination Eligibility Minimum 75% attendance in each course Students must secure at least 75% attendance in the respective course to be eligible to appear for the Mid Semester/Trimester Examination of that course. [manual2.pdf.pdf, page 29]
Verified Citations: [manual2.pdf.pdf, page 47], [manual2.pdf.pdf, page 29]
```

- **Status:** **PASS**

### Conversation 3: Ticket Lookup (By ID) — **PASS**

- **User Query:** `Look up ticket T101.`
- **Expected Behavior:** Call `ticket_lookup` for `T101` and return Rahul's high-priority repair ticket from `day2/tickets.csv`.
- **Tools Called:** `ticket_lookup`
- **Actual Result:**

```text
**Ticket Lookup (`T101` — 1 match(es)):**
- `T101` | Customer: Rahul | Service: repair | Priority: high | Created: 2026-11-24
```

- **Status:** **PASS**

### Conversation 4: Ticket Lookup (Filter by Priority) — **PASS**

- **User Query:** `Show me all high priority tickets.`
- **Expected Behavior:** Call `ticket_lookup` for `high` and return both matching tickets (`T101` Rahul and `T104` Anu).
- **Tools Called:** `ticket_lookup`
- **Actual Result:**

```text
**Ticket Lookup (`high` — 2 match(es)):**
- `T101` | Customer: Rahul | Service: repair | Priority: high | Created: 2026-11-24
- `T104` | Customer: Anu | Service: installation | Priority: high | Created: 2026-11-24
```

- **Status:** **PASS**

### Conversation 5: Calculator — **PASS**

- **User Query:** `Calculate (120 + 80) * 3 - 45`
- **Expected Behavior:** Call `calculator` with `(120 + 80) * 3 - 45` and return exact result `555`.
- **Tools Called:** `calculator`
- **Actual Result:**

```text
**Calculation:** `(120 + 80) * 3 - 45` = **`555`**
```

- **Status:** **PASS**

### Conversation 6: Tool Combination (RAG + Calculator) — **PASS**

- **User Query:** `What is the library late return fine per day, and how much would 6 days late cost?`
- **Expected Behavior:** Call `rag_search` first to find Rs. 5/day fine `[manual2.pdf.pdf, page 11]`, then chain `calculator` to compute `5 * 6 = 30`.
- **Tools Called:** `rag_search`, `calculator`
- **Actual Result:**

```text
**Knowledge Base Search (status: `answered`, pipeline: `improved`):**
- s, a fine of Rs.5/- per day is charged. The fines, if any, are to be paid through smart cards. 3. For final year students, the issue of books stops a week before the end semester examinations. [manual2.pdf.pdf, page 11]
Verified Citations: [manual2.pdf.pdf, page 11]

**Calculation:** `5 * 6` = **`30`**
```

- **Status:** **PASS**

### Conversation 7: Tool Combination (Ticket Lookup + Calculator) — **PASS**

- **User Query:** `List all high priority tickets and calculate the total cost if each costs 750.`
- **Expected Behavior:** Call `ticket_lookup` first (finds 2 high-priority tickets: `T101`, `T104`), then chain `calculator` to compute `2 * 750 = 1500`.
- **Tools Called:** `ticket_lookup`, `calculator`
- **Actual Result:**

```text
**Ticket Lookup (`high` — 2 match(es)):**
- `T101` | Customer: Rahul | Service: repair | Priority: high | Created: 2026-11-24
- `T104` | Customer: Anu | Service: installation | Priority: high | Created: 2026-11-24

**Calculation:** `2 * 750` = **`1500`**
```

- **Status:** **PASS**

### Conversation 8: Ambiguous Question — **PASS**

- **User Query:** `Can you check that for me?`
- **Expected Behavior:** Do NOT guess or call a random tool; respond with a clarifying question asking for ticket ID, topic, or numbers.
- **Tools Called:** none
- **Actual Result:**

```text
Your request is a bit ambiguous, so I don't want to guess. Please share more details—for example:
- A **ticket ID** (e.g., `T101`), customer name, priority, or service type for ticket lookup
- A **specific policy/handbook topic** (e.g., library fine, attendance rule, handbook review)
- **Numbers or an expression** (e.g., `6 * 5`) for a calculation
- Or say **create a ticket** with customer name, service type, priority, and issue summary.
```

- **Status:** **PASS**

### Conversation 9: Human Approval Interrupt (Approved) — **PASS**

- **User Query:** `Create a high priority repair ticket for Meera about a broken AC unit.`
- **Expected Behavior:** Pause via LangGraph `interrupt()` before ticket creation; after resuming with `approved=True`, create ticket `T106`.
- **Tools Called:** none
- **Human Approval Interrupt:** Triggered via LangGraph `interrupt()`; resumed with `approved=True` (note: `Approved by ops lead`)
- **Actual Result:**

```text
Approved! Created new OpsPilot ticket **`T106`**:
- Customer: Meera
- Service Type: repair
- Priority: high
- Summary: a broken AC unit
- Created Date: 2026-12-29
- Approval Note: Approved by ops lead
```

- **Status:** **PASS**

### Conversation 10: Human Approval Interrupt (Rejected) — **PASS**

- **User Query:** `Open a low priority cleaning ticket for Vikram about lobby floor cleaning.`
- **Expected Behavior:** Pause via LangGraph `interrupt()` before ticket creation; after resuming with `approved=False`, stop without creating a ticket.
- **Tools Called:** none
- **Human Approval Interrupt:** Triggered via LangGraph `interrupt()`; resumed with `approved=False` (note: `Duplicate request`)
- **Actual Result:**

```text
Ticket creation was **rejected** by the reviewer. No ticket was created.
- Cancelled Request: customer=Vikram, service=cleaning, priority=low
- Reviewer Note: Duplicate request
```

- **Status:** **PASS**
