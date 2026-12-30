# Day 20 – Streaming Frontend

Signal: **Frontend & Evals**  
Artifact: **Local Next.js streaming chat UI, FastAPI SSE + feedback extensions, automated tests, and real UI screenshots**

---

## 1. Day 20 Objective

Build a modern, responsive **Next.js (App Router)** chat interface that:

- Streams grounded answers in real time from the existing Day 13 FastAPI `/ask` RAG backend (wrapping Day 11 `ImprovedRAGPipeline` / Day 10 `RAGPipeline` and Day 8 document chunks).
- Displays verified **clickable citation chips** with document name, page number, retrieval scores, and source excerpts (without inventing citations).
- Supports persistent **thumbs-up / thumbs-down feedback** stored in SQLite via a dedicated backend endpoint.
- Handles loading indicators, progressive partial responses, empty/no-citation states, error banners, and mobile/desktop responsiveness.
- Preserves all previous days (`day2/`–`day19/`) untouched.

---

## 2. Technologies Used

| Layer | Technology |
| --- | --- |
| Frontend Framework | Next.js 15 (App Router), React 19, TypeScript 5 |
| Styling & Icons | Tailwind CSS 3.4, `lucide-react` |
| Backend API | FastAPI, Uvicorn, Pydantic v2, Server-Sent Events (SSE) |
| RAG Pipeline (reused) | Day 13 `app.auth` & `app.rag_service`, Day 11 `ImprovedRAGPipeline`, Day 10 guardrails & citations, Day 8 `fixed_chunks.json` |
| Feedback Storage | SQLite (`sqlite3`, zero extra DB dependencies) |
| Testing | `pytest` + FastAPI `TestClient` (backend), `vitest` (frontend) |

---

## 3. Architecture and Request Flow

To keep the API key (`API_KEY`) completely out of the browser bundle, the Next.js App Router exposes lightweight server-side API route proxies (`/api/health`, `/api/ask/stream`, `/api/feedback`) that forward requests to the FastAPI backend using `BACKEND_API_KEY`. FastAPI also includes configured `CORSMiddleware` for direct cross-origin requests when needed.

```text
Browser (Next.js Chat UI)
   │
   ├── GET  /api/health      ──► FastAPI GET  /health
   ├── POST /api/ask/stream  ──► FastAPI POST /ask/stream (SSE, X-API-Key)
   │                                 └── Day 13 get_rag_pipeline()
   │                                       └── Day 11 ImprovedRAGPipeline
   │                                             └── day8/fixed_chunks.json (531 chunks)
   └── POST /api/feedback    ──► FastAPI POST /feedback (X-API-Key)
                                     └── SQLite (feedback.db, UNIQUE message_id)
```

### SSE Streaming Event Sequence

1. `event: start` — `{ request_id, message_id, pipeline }`
2. `event: token` — `{ token }` (progressive readable chunks of the grounded answer)
3. `event: citations` — `{ citations, citations_verified, sources, retrieval_scores, pii_entities_detected, status, refused, blocked, llm_mode }`
4. `event: done` — `{ request_id, message_id, completed: true }`
5. `event: error` — `{ detail }` (safe error message if pipeline execution fails)

The existing `POST /ask` endpoint remains **100% backward-compatible**: it returns standard JSON by default, or streams SSE when `stream: true` is sent in the JSON body, `?stream=true` is passed as a query param, or `Accept: text/event-stream` is included.

---

## 4. Folder Structure

```text
day20/
├── backend/
│   ├── __init__.py
│   ├── main.py                # FastAPI app: CORS, SSE streaming, /ask, /feedback
│   ├── schemas.py             # Pydantic request/response models
│   ├── feedback_store.py      # Thread-safe SQLite feedback storage
│   └── tests/
│       └── test_backend.py    # Unit + real Day 11 RAG integration tests
├── frontend/
│   ├── package.json
│   ├── next.config.mjs
│   ├── tailwind.config.ts
│   ├── tsconfig.json
│   ├── .env.example
│   └── src/
│       ├── app/
│       │   ├── api/
│       │   │   ├── ask/stream/route.ts
│       │   │   ├── feedback/route.ts
│       │   │   └── health/route.ts
│       │   ├── globals.css
│       │   ├── layout.tsx
│       │   └── page.tsx
│       ├── components/
│       │   ├── ChatInterface.tsx
│       │   ├── MessageBubble.tsx
│       │   └── CitationModal.tsx
│       ├── lib/
│       │   ├── server-config.ts
│       │   ├── stream.ts
│       │   └── types.ts
│       └── __tests__/
│           └── stream.test.ts
├── screenshots/               # Real UI screenshots captured via headless Chrome
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Installation Instructions

### Backend (reuses existing `day8/.venv`)

The FastAPI backend reuses the RAG packages already installed in `day8/.venv`. If you need to install Day 20 backend packages in another environment:

```powershell
C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day8\.venv\Scripts\python.exe -m pip install -r day20\requirements.txt
```

### Frontend

```powershell
cd day20\frontend
npm install
```

---

## 6. Environment Setup

Copy the example environment files and set a matching random key (never commit `.env` or `.env.local`):

```powershell
Copy-Item day20\.env.example day20\.env
Copy-Item day20\frontend\.env.example day20\frontend\.env.local
```

Key variables:

| Variable | Side | Purpose |
| --- | --- | --- |
| `API_KEY` | Backend | Required secret checked on `X-API-Key` header |
| `CORS_ORIGINS` | Backend | Allowed origins (default `http://localhost:3000,http://127.0.0.1:3000`) |
| `RAG_PIPELINE_MODE` | Backend | `improved` (Day 11, default) or `baseline` (Day 10) |
| `STREAM_DELAY_MS` | Backend | Token pacing delay in ms (default `18`; set `0` for tests) |
| `FEEDBACK_DB_PATH` | Backend | Optional override path for SQLite `feedback.db` |
| `GROQ_API_KEY` | Backend | Optional Groq LLM key (defaults to extractive fallback if unset) |
| `BACKEND_API_URL` | Frontend (server) | FastAPI URL used by Next.js API proxy routes |
| `BACKEND_API_KEY` | Frontend (server) | Matches backend `API_KEY`; never exposed to browser |

---

## 7. How to Run Backend

From `day20/backend`:

```powershell
$env:API_KEY = "your-local-dev-key"
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day20\backend
..\..\day8\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Verify health:

```powershell
curl http://127.0.0.1:8000/health
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

---

## 8. How to Run Frontend

In a second terminal:

```powershell
$env:BACKEND_API_URL = "http://127.0.0.1:8000"
$env:BACKEND_API_KEY = "your-local-dev-key"
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day20\frontend
npm run dev
```

Open `http://localhost:3000`.

For a production build:

```powershell
npm run build
npm run start
```

---

## 9. Streaming Explanation

- The FastAPI backend wraps the synchronous `pipeline.answer(question)` call inside `asyncio.to_thread(...)` so the event loop stays responsive.
- It streams the grounded response as Server-Sent Events (`text/event-stream`) with `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`.
- On the frontend, `ChatInterface.tsx` reads the `ReadableStream` via `response.body.getReader()`, decodes UTF-8 chunks incrementally, and parses complete frames with `drainSSEBuffer()`.
- Users see animated loading dots before the first token, progressive text with a blinking cursor during streaming, and a **Stop** button wired to `AbortController` to cancel in-flight generation cleanly.

---

## 10. Citation Chips Explanation

- After streaming completes, the `citations` SSE event delivers verified inline citations (`[source, page]`) and retrieved source chunk metadata (`chunk_id`, `dense_score`, `rerank_score`, and real chunk `excerpt` text when available).
- `buildCitationChips()` deduplicates citations and displays them as clickable pill chips (`manual1.pdf · p. 1`).
- Clicking any chip opens `CitationModal.tsx` showing the document name, raw source filename, page number, chunk ID, verification badge, dense/rerank similarity scores, and the retrieved excerpt.
- If a response is refused or blocked and has no citations, the UI displays *"No source citations for this response."* and never fabricates references.

---

## 11. Feedback API Explanation

- Every completed assistant message receives a unique `message_id` from the backend (`msg_...`).
- Clicking **Thumbs up** or **Thumbs down** sends a `POST /api/feedback` request (proxied to FastAPI `POST /feedback`) containing `message_id`, `question`, `answer`, `rating` (`"up"` | `"down"`), and `citations`.
- `FeedbackStore` persists records in SQLite with a UTC ISO-8601 `created_at` timestamp.
- A `UNIQUE(message_id)` constraint prevents duplicate submissions (`HTTP 409 Conflict`).
- After submission, the UI locks the buttons and displays **"Feedback saved"**. Aggregate counts are available at `GET /feedback/summary`.

---

## 12. Testing Commands and Results

### Backend (`pytest`)

```powershell
& "C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day8\.venv\Scripts\python.exe" -m pytest day20\backend\tests\test_backend.py -v
```

Result: **10 passed in 161.13s**
- `test_health_reports_streaming_and_feedback` PASSED
- `test_ask_json_backward_compatible` PASSED
- `test_ask_stream_sse_sequence` PASSED
- `test_ask_content_negotiation_streams_sse` PASSED
- `test_ask_stream_no_citations_refusal` PASSED
- `test_ask_stream_error_event` PASSED
- `test_feedback_persistence_and_duplicate_prevention` PASSED
- `test_auth_and_validation_guards` PASSED
- `test_cors_allows_localhost_3000` PASSED
- `test_real_rag_pipeline_stream_end_to_end` PASSED (real Day 11 `ImprovedRAGPipeline`)

### Frontend (TypeScript, Vitest, Production Build)

```powershell
cd day20\frontend
npm run lint     # tsc --noEmit -> PASS (0 errors)
npm test         # vitest run   -> 7 passed (7)
npm run build    # next build   -> Compiled successfully (Next.js 15.5.31)
```

---

## 13. Screenshots

### Welcome Screen (Backend Online)
![Welcome Screen](screenshots/01-welcome-screen.png)

### Streamed RAG Answer with Verified Citation Chips
![Streamed Answer and Citations](screenshots/02-streaming-answer-citations.png)

### Citation Details Modal (Source Metadata & Excerpt)
![Citation Detail Modal](screenshots/03-citation-detail-modal.png)

### Feedback Submitted Confirmation
![Feedback Submitted](screenshots/04-feedback-submitted.png)

### Responsive Mobile View (390×844)
![Mobile View](screenshots/05-mobile-view.png)

---

## 14. What I Learned

- **Keeping secrets out of the browser:** Proxying `/ask/stream` and `/feedback` through Next.js App Router route handlers ensures `API_KEY` stays strictly server-side while still streaming SSE bytes with zero buffering.
- **Backward-compatible streaming:** Supporting both JSON (`POST /ask`) and SSE (`POST /ask/stream` or `Accept: text/event-stream`) lets older clients keep working while enabling progressive rendering for the chat UI.
- **Trustworthy citations:** Separating grounded content tokens from structured `citations` SSE metadata makes it easy to render interactive citation chips with real scores and excerpts—and handle low-evidence refusals cleanly without hallucinated sources.
- **Eval-ready feedback loops:** Persisting `message_id`, question, answer, rating, citations, and timestamp with a uniqueness constraint provides a clean foundation for future RAG evaluation pipelines.
