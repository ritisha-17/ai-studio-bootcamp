"""Day 13 – FastAPI Service wrapping the existing Day 10 / Day 11 RAG pipeline.

Endpoints:
  GET  /health  – Lightweight health check (does NOT depend on the LLM).
  POST /ask     – Protected RAG question-answering endpoint with citations.
  GET  /docs    – Interactive OpenAPI / Swagger UI documentation.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status

from app.auth import verify_api_key
from app.rag_service import (
    chunks_file_exists,
    get_pipeline_mode,
    get_rag_pipeline,
    rag_manager,
)
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    RetrievalScores,
    SourceChunk,
)

# Load .env files if present without overriding real environment variables.
DAY13_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DAY13_DIR.parent
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(DAY13_DIR / ".env", override=False)

APP_NAME = "ai-studio-bootcamp-rag-api"
APP_VERSION = "1.0.0"

# Configure basic structured logging (only non-sensitive request metadata).
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("day13.api")

app = FastAPI(
    title="AI Studio Bootcamp – RAG API (Day 13)",
    description=(
        "FastAPI service wrapping the repository's existing grounded RAG pipeline "
        "(Day 8 chunks, Day 9 hybrid BM25 + dense + Cross-Encoder reranking, "
        "Day 10 guardrails & citations, and Day 11 improved list-safe extraction)."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.middleware("http")
async def log_requests_safely(request: Request, call_next) -> Response:
    """Log safe request metadata without exposing secrets or personal data.

    Logged fields: request_id, HTTP method, URL path, status code, duration_ms.
    Never logged: headers (such as X-API-Key), query strings, request/response
    bodies, user questions, or PII.
    """
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.error(
            "request_id=%s method=%s path=%s status=500 duration_ms=%.2f error=unhandled_exception",
            request_id,
            request.method,
            request.url.path,
            duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Check API health status",
)
def health_check() -> HealthResponse:
    """Return service health metadata without calling or depending on the LLM."""
    return HealthResponse(
        status="ok",
        service=APP_NAME,
        version=APP_VERSION,
        pipeline_mode=rag_manager.loaded_mode if rag_manager.is_loaded else get_pipeline_mode(),
        pipeline_loaded=rag_manager.is_loaded,
        chunks_available=chunks_file_exists(),
        llm_configured=bool(os.getenv("GROQ_API_KEY", "").strip()),
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Ask a grounded question with citations",
    dependencies=[Depends(verify_api_key)],
    responses={
        401: {"description": "Missing or invalid X-API-Key header."},
        422: {"description": "Request validation failed (e.g., blank question)."},
        500: {"description": "Server API_KEY is not configured or pipeline error."},
        503: {"description": "RAG pipeline could not be initialized."},
    },
)
def ask_question(
    payload: AskRequest,
    pipeline: Any = Depends(get_rag_pipeline),
) -> AskResponse:
    """Run the existing RAG pipeline on the validated question and return citations.

    Authentication is enforced via FastAPI dependency injection (`verify_api_key`).
    The RAG pipeline is also injected via `get_rag_pipeline`, keeping route code
    focused solely on request/response mapping.
    """
    try:
        result = pipeline.answer(payload.question)
    except FileNotFoundError as exc:
        logger.error("RAG initialization data missing: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG knowledge base chunks are unavailable.",
        ) from exc
    except Exception as exc:
        logger.error("RAG pipeline execution failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the question.",
        ) from exc

    scores_raw = result.get("retrieval_scores", {}) or {}
    sources = [
        SourceChunk(
            source=chunk["source"],
            page=int(chunk["page"]),
            chunk_id=chunk.get("chunk_id"),
            dense_score=chunk.get("dense_score"),
            rerank_score=chunk.get("rerank_score"),
        )
        for chunk in result.get("retrieved_chunks", [])
    ]

    # Return only the count of masked PII entities, never raw PII values.
    pii_count = len(result.get("pii_detected", []) or [])

    return AskResponse(
        answer=result["answer"],
        status=result["status"],
        refused=bool(result.get("refused", False)),
        blocked=bool(result.get("blocked", False)),
        citations=list(result.get("citations", [])),
        citations_verified=bool(result.get("citations_verified", True)),
        sources=sources,
        retrieval_scores=RetrievalScores(
            best_dense=scores_raw.get("best_dense"),
            best_rerank=scores_raw.get("best_rerank"),
            min_dense_threshold=scores_raw.get("min_dense_threshold"),
            min_rerank_threshold=scores_raw.get("min_rerank_threshold"),
        ),
        pii_entities_detected=pii_count,
        pipeline=rag_manager.loaded_mode if rag_manager.is_loaded else get_pipeline_mode(),
        llm_mode=result.get("llm_mode", "unknown"),
    )
