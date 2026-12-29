# Day 13 – FastAPI Service

Wrap the repository's existing grounded RAG pipeline as a production-style **FastAPI** service with `/health`, `/ask`, API-key authentication, Pydantic validation, privacy-safe request logging, interactive OpenAPI docs (`/docs`), and automated `TestClient` tests.

No previous day folders (`day2`–`day11`) were modified or deleted.

---

## Architecture & Reused Components

Instead of duplicating retrieval, chunking, or guardrail logic, `day13/app/rag_service.py` wraps the existing pipeline directly:

- **Chunks:** `day8/fixed_chunks.json`
- **Retrieval:** Day 9 hybrid BM25 + dense embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) + RRF fusion + Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Guardrails & Citations:** Day 10 (`day10/rag.py` and `day10/guardrails.py`) — prompt-injection blocking, Microsoft Presidio PII masking, calibrated refusal thresholds, and verified `[source, page]` citations
- **Default Extraction Upgrade:** Day 11 (`day11/improved_rag.py`) — hybrid Dense + Cross-Encoder list-safe passage extraction (`RAG_PIPELINE_MODE=improved`; switch to Day 10 with `RAG_PIPELINE_MODE=baseline`)
- **LLM Mode:** Uses Groq LLM when `GROQ_API_KEY` is configured in your environment/`.env`; otherwise runs transparently in grounded `extractive-fallback` mode.

---

## Files Created

| File | Purpose |
|---|---|
| `app/__init__.py` | Marks `app` as a Python package |
| `app/main.py` | FastAPI application, privacy-safe request logging middleware, `GET /health`, `POST /ask`, and OpenAPI docs configuration |
| `app/auth.py` | FastAPI dependency injection (`verify_api_key`) using `APIKeyHeader` (`X-API-Key`) and constant-time `secrets.compare_digest` |
| `app/schemas.py` | Pydantic request/response models (`HealthResponse`, `AskRequest`, `AskResponse`, `SourceChunk`, `RetrievalScores`) |
| `app/rag_service.py` | Thread-safe lazy wrapper importing Day 11 `ImprovedRAGPipeline` / Day 10 `RAGPipeline` and exposing `get_rag_pipeline` dependency |
| `tests/__init__.py` | Marks `tests` as a Python package |
| `tests/test_api.py` | Automated `TestClient` suite (8 isolated contract tests + 1 real end-to-end RAG integration test) |
| `requirements.txt` | Minimal additional dependencies for Day 13 |
| `.env.example` | Safe environment variable template (never commit real `.env`) |
| `README.md` | Setup, authentication, endpoints, running, and testing documentation |

---

## Endpoints

| Method | Path | Auth Required | Description |
|---|---|---|---|
| `GET` | `/health` | No | Lightweight health check returning service status, pipeline mode, chunk availability, and whether `GROQ_API_KEY` is set. **Does not call or depend on the LLM.** |
| `POST` | `/ask` | Yes (`X-API-Key`) | Accepts `{"question": "..."}`, runs the RAG pipeline with guardrails, and returns a grounded answer with verified `[source, page]` citations, source metadata, retrieval scores, and masked PII entity count. |
| `GET` | `/docs` | No | Interactive Swagger UI OpenAPI documentation (includes **Authorize** button for `X-API-Key`). |
| `GET` | `/redoc` | No | ReDoc OpenAPI documentation. |
| `GET` | `/openapi.json` | No | Machine-readable OpenAPI schema. |

### Example `GET /health` Response

```json
{
  "status": "ok",
  "service": "ai-studio-bootcamp-rag-api",
  "version": "1.0.0",
  "pipeline_mode": "improved",
  "pipeline_loaded": false,
  "chunks_available": true,
  "llm_configured": false
}
```

### Example `POST /ask` Request

```json
{
  "question": "How often should the employee handbook be reviewed?"
}
```

Required header:

```text
X-API-Key: <your-API_KEY-value>
```

### Example `POST /ask` Response

```json
{
  "answer": "- The handbook should be reviewed annually... [manual1.pdf.pdf, page 1]",
  "status": "answered",
  "refused": false,
  "blocked": false,
  "citations": ["[manual1.pdf.pdf, page 1]"],
  "citations_verified": true,
  "sources": [
    {
      "source": "manual1.pdf.pdf",
      "page": 1,
      "chunk_id": 0,
      "dense_score": 0.6842,
      "rerank_score": 4.2156
    }
  ],
  "retrieval_scores": {
    "best_dense": 0.6842,
    "best_rerank": 4.2156,
    "min_dense_threshold": 0.45,
    "min_rerank_threshold": 0.0
  },
  "pii_entities_detected": 0,
  "pipeline": "improved",
  "llm_mode": "extractive-fallback (GROQ_API_KEY not set)"
}
```

---

## Authentication & Security

- `POST /ask` is protected by `Depends(verify_api_key)` in `app/auth.py`, keeping auth logic completely separate from the route handler.
- The server reads the expected secret from the **`API_KEY`** environment variable (matching the repository root `.env.example`). No secrets are hardcoded.
- Clients pass the key via the **`X-API-Key`** HTTP header.
- Verification uses `secrets.compare_digest` to prevent timing attacks.
- **Fail-closed behavior:** if `API_KEY` is not set on the server, `/ask` returns HTTP `500` instead of permitting access.
- Missing or invalid `X-API-Key` returns HTTP `401 Unauthorized`.
- **Privacy-safe logging:** `log_requests_safely` middleware logs only `request_id`, HTTP method, path, status code, and `duration_ms`. It never logs headers (`X-API-Key`), query strings, request/response bodies, user questions, or PII.

---

## Setup

From the repository root using the existing `day8/.venv`:

```powershell
# 1. Install minimal Day 13 dependencies
.\day8\.venv\Scripts\python.exe -m pip install -r day13\requirements.txt

# 2. Configure API_KEY (choose either option)

# Option A: Copy template to day13/.env (already gitignored) and edit API_KEY
Copy-Item day13\.env.example day13\.env

# Option B: Set directly in your current PowerShell session
$env:API_KEY = "replace-with-a-strong-local-key"
```

Optional environment variables (see `day13/.env.example`):

- `RAG_PIPELINE_MODE`: `improved` (default, Day 11) or `baseline` (Day 10)
- `GROQ_API_KEY`: enables Groq LLM synthesis when set
- `GROQ_MODEL`: optional model override (defaults to Day 10's `openai/gpt-oss-20b`)
- `LOG_LEVEL`: logging level (default: `INFO`)

---

## Running the API Server

From the repository root:

```powershell
cd day13
..\day8\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open:

- Swagger UI OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

To test `POST /ask` in Swagger UI:
1. Open `http://127.0.0.1:8000/docs`.
2. Click **Authorize**, enter your `API_KEY` value, and click **Authorize**.
3. Expand **POST /ask** → **Try it out** → enter a question → **Execute**.

To test with PowerShell (`Invoke-RestMethod`):

```powershell
# Health check (no API key required)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

# Protected /ask call
$headers = @{ "X-API-Key" = $env:API_KEY }
$body = @{ question = "How often should the employee handbook be reviewed?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

> **Note:** The first `/ask` request lazily loads the embedding, Cross-Encoder, and Presidio spaCy models into memory once (cold start takes roughly a minute on this machine); subsequent requests reuse the loaded pipeline. `/health` returns immediately without loading any models or calling an LLM.

---

## Running Automated Tests

From the repository root:

```powershell
.\day8\.venv\Scripts\python.exe -m pytest day13\tests\test_api.py -v
```

### Tests Included (9 total)

1. `test_health_succeeds_without_llm` — `/health` returns `200 OK` without `GROQ_API_KEY`.
2. `test_ask_with_valid_api_key` — `/ask` returns `200 OK`, grounded answer, verified citations, and structured sources.
3. `test_ask_rejects_missing_api_key` — `/ask` returns `401` when `X-API-Key` is missing.
4. `test_ask_rejects_invalid_api_key` — `/ask` returns `401` when `X-API-Key` is wrong.
5. `test_ask_fails_closed_when_server_api_key_missing` — `/ask` returns `500` when server `API_KEY` is unset.
6. `test_ask_rejects_blank_question` — Pydantic rejects blank/whitespace questions with `422`.
7. `test_request_logging_does_not_expose_secrets_or_pii` — verifies logs never contain the API key, question text, or email PII.
8. `test_openapi_docs_and_security_scheme` — `/docs` and `/openapi.json` serve live docs with `/health`, `/ask`, and `X-API-Key` header scheme.
9. `test_ask_real_rag_pipeline_end_to_end` — runs the real Day 11/Day 10 RAG pipeline end-to-end (in-domain question with verified citations, off-topic refusal, and prompt-injection block).

### Verified Test Run Output

```text
9 passed in 71.69s (0:01:11)
```
