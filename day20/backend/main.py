"""Day 20 FastAPI backend adding SSE streaming, CORS, and Feedback API.

Reuses the repository's existing Day 13 FastAPI modules and Day 10/11 RAG
pipelines directly—zero duplicated retrieval, guardrail, or citation code.

Endpoints:
  GET  /health            – Service health check (no LLM dependency).
  POST /ask               – Backward-compatible JSON response, OR SSE stream
                            when `stream=true` or `Accept: text/event-stream`.
  POST /ask/stream        – Dedicated SSE streaming endpoint.
  POST /feedback          – Persist thumbs-up / thumbs-down feedback in SQLite.
  GET  /feedback          – List stored feedback records (protected).
  GET  /feedback/summary  – Aggregate feedback counts (protected).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

DAY20_BACKEND_DIR = Path(__file__).resolve().parent
DAY20_DIR = DAY20_BACKEND_DIR.parent
REPO_ROOT = DAY20_DIR.parent
DAY13_DIR = REPO_ROOT / "day13"

# Load environment files without overriding real process env vars.
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(DAY13_DIR / ".env", override=False)
load_dotenv(DAY20_DIR / ".env", override=False)

# Make Day 13 modules importable directly so we reuse auth and RAG service.
for path in (str(DAY20_BACKEND_DIR), str(DAY13_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.auth import verify_api_key  # noqa: E402
from app.rag_service import (  # noqa: E402
    chunks_file_exists,
    get_pipeline_mode,
    get_rag_pipeline,
    rag_manager,
)

from feedback_store import (  # noqa: E402
    DuplicateFeedbackError,
    FeedbackStore,
    get_feedback_store,
)
from schemas import (  # noqa: E402
    AskRequest,
    AskResponse,
    FeedbackRecord,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackSummary,
    HealthResponse,
    RetrievalScores,
    SourceChunk,
)

APP_NAME = "ai-studio-bootcamp-day20-api"
APP_VERSION = "1.0.0"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("day20.api")


def _parse_cors_origins() -> List[str]:
    """Parse comma-separated CORS origins from env."""
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


def _get_stream_delay_seconds() -> float:
    """Optional token pacing delay (ms) for readable progressive streaming."""
    raw = os.getenv("STREAM_DELAY_MS", "18").strip()
    try:
        delay_ms = max(0.0, min(float(raw), 250.0))
    except ValueError:
        delay_ms = 18.0
    return delay_ms / 1000.0


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _tokenize_for_stream(text: str) -> List[str]:
    """Split text into readable token chunks while preserving exact whitespace."""
    if not text:
        return []
    return re.findall(r"\S+\s*|\s+", text)


def _clean_excerpt(text: Any, max_len: int = 360) -> str | None:
    """Trim real retrieved chunk text cleanly without inventing content."""
    if not isinstance(text, str):
        return None
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return None
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 3].rstrip() + "..."


def _build_sources(result: Dict[str, Any]) -> List[SourceChunk]:
    """Map pipeline retrieved_chunks to typed SourceChunk objects."""
    sources: List[SourceChunk] = []
    for chunk in result.get("retrieved_chunks", []) or []:
        source_name = chunk.get("source")
        page = chunk.get("page")
        if not source_name or page is None:
            continue
        sources.append(
            SourceChunk(
                source=str(source_name),
                page=int(page),
                chunk_id=chunk.get("chunk_id"),
                dense_score=chunk.get("dense_score"),
                rerank_score=chunk.get("rerank_score"),
                excerpt=_clean_excerpt(chunk.get("text")),
            )
        )
    return sources


def _map_rag_result(result: Dict[str, Any], message_id: str) -> AskResponse:
    """Map the Day 10/11 RAG pipeline dict to AskResponse."""
    scores_raw = result.get("retrieval_scores", {}) or {}
    pii_count = len(result.get("pii_detected", []) or [])

    return AskResponse(
        message_id=message_id,
        answer=result.get("answer", ""),
        status=result.get("status", "answered"),
        refused=bool(result.get("refused", False)),
        blocked=bool(result.get("blocked", False)),
        citations=list(result.get("citations", []) or []),
        citations_verified=bool(result.get("citations_verified", True)),
        sources=_build_sources(result),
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


async def _stream_rag_events(
    *,
    question: str,
    pipeline: Any,
    request_id: str,
    message_id: str,
) -> AsyncGenerator[str, None]:
    """Run the existing RAG pipeline and stream the response via SSE events.

    Event sequence:
      1. `start`     – Stream metadata (request_id, message_id, pipeline mode).
      2. `token`     – Readable chunks of the grounded answer text.
      3. `citations` – Verified citations, retrieved sources, scores, and status.
      4. `done`      – Completion marker.
    On error:
      - `error`      – Safe error message without leaking internals or secrets.
    """
    pipeline_mode = rag_manager.loaded_mode if rag_manager.is_loaded else get_pipeline_mode()
    yield _format_sse(
        "start",
        {
            "request_id": request_id,
            "message_id": message_id,
            "pipeline": pipeline_mode,
        },
    )

    try:
        # Run synchronous RAG work in a worker thread so the event loop stays responsive.
        result = await asyncio.to_thread(pipeline.answer, question)
    except FileNotFoundError:
        logger.error("request_id=%s RAG chunks unavailable", request_id)
        yield _format_sse(
            "error",
            {"detail": "RAG knowledge base chunks are unavailable."},
        )
        return
    except Exception as exc:
        logger.error("request_id=%s RAG execution failed: %s", request_id, type(exc).__name__)
        yield _format_sse(
            "error",
            {"detail": "An internal error occurred while processing the question."},
        )
        return

    mapped = _map_rag_result(result, message_id=message_id)
    delay_s = _get_stream_delay_seconds()

    for token in _tokenize_for_stream(mapped.answer):
        yield _format_sse("token", {"token": token})
        if delay_s > 0:
            await asyncio.sleep(delay_s)

    yield _format_sse(
        "citations",
        {
            "message_id": mapped.message_id,
            "status": mapped.status,
            "refused": mapped.refused,
            "blocked": mapped.blocked,
            "citations": mapped.citations,
            "citations_verified": mapped.citations_verified,
            "sources": [src.model_dump() for src in mapped.sources],
            "retrieval_scores": mapped.retrieval_scores.model_dump(),
            "pii_entities_detected": mapped.pii_entities_detected,
            "pipeline": mapped.pipeline,
            "llm_mode": mapped.llm_mode,
        },
    )

    yield _format_sse(
        "done",
        {
            "request_id": request_id,
            "message_id": message_id,
            "completed": True,
        },
    )


app = FastAPI(
    title="AI Studio Bootcamp – Streaming RAG & Feedback API (Day 20)",
    description=(
        "Extends the Day 13 FastAPI RAG service with Server-Sent Events (SSE) "
        "streaming, CORS support for Next.js, and persistent SQLite feedback storage."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Accept"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def log_requests_safely(request: Request, call_next) -> Response:
    """Log safe request metadata without secrets, bodies, questions, or PII."""
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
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
    summary="Check Day 20 API health status",
)
def health_check() -> HealthResponse:
    """Return service health metadata without depending on the LLM."""
    return HealthResponse(
        status="ok",
        service=APP_NAME,
        version=APP_VERSION,
        pipeline_mode=rag_manager.loaded_mode if rag_manager.is_loaded else get_pipeline_mode(),
        pipeline_loaded=rag_manager.is_loaded,
        chunks_available=chunks_file_exists(),
        llm_configured=bool(os.getenv("GROQ_API_KEY", "").strip()),
        streaming_enabled=True,
        feedback_enabled=True,
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Ask a grounded question (JSON or SSE stream)",
    dependencies=[Depends(verify_api_key)],
    responses={
        401: {"description": "Missing or invalid X-API-Key header."},
        422: {"description": "Request validation failed."},
        500: {"description": "Server API_KEY missing or pipeline error."},
        503: {"description": "RAG knowledge base chunks are unavailable."},
    },
)
async def ask_question(
    request: Request,
    payload: AskRequest,
    stream: bool = Query(default=False, description="Return SSE stream when true."),
    pipeline: Any = Depends(get_rag_pipeline),
):
    """Return standard JSON by default, or SSE stream when requested."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4())[:8])
    message_id = f"msg_{uuid.uuid4().hex[:12]}"
    accept_header = request.headers.get("accept", "").lower()
    wants_stream = payload.stream or stream or ("text/event-stream" in accept_header)

    if wants_stream:
        return StreamingResponse(
            _stream_rag_events(
                question=payload.question,
                pipeline=pipeline,
                request_id=request_id,
                message_id=message_id,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = await asyncio.to_thread(pipeline.answer, payload.question)
    except FileNotFoundError as exc:
        logger.error("request_id=%s RAG chunks missing", request_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG knowledge base chunks are unavailable.",
        ) from exc
    except Exception as exc:
        logger.error("request_id=%s RAG execution failed: %s", request_id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the question.",
        ) from exc

    return _map_rag_result(result, message_id=message_id)


@app.post(
    "/ask/stream",
    tags=["RAG"],
    summary="Stream a grounded answer over Server-Sent Events (SSE)",
    dependencies=[Depends(verify_api_key)],
    responses={
        200: {"content": {"text/event-stream": {}}},
        401: {"description": "Missing or invalid X-API-Key header."},
        422: {"description": "Request validation failed."},
        500: {"description": "Server API_KEY missing."},
    },
)
async def ask_question_stream(
    request: Request,
    payload: AskRequest,
    pipeline: Any = Depends(get_rag_pipeline),
) -> StreamingResponse:
    """Dedicated SSE endpoint that streams answer tokens, citations, and completion."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4())[:8])
    message_id = f"msg_{uuid.uuid4().hex[:12]}"

    return StreamingResponse(
        _stream_rag_events(
            question=payload.question,
            pipeline=pipeline,
            request_id=request_id,
            message_id=message_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Feedback"],
    summary="Submit thumbs-up or thumbs-down feedback",
    dependencies=[Depends(verify_api_key)],
    responses={
        401: {"description": "Missing or invalid X-API-Key header."},
        409: {"description": "Feedback already submitted for this message."},
        422: {"description": "Invalid feedback payload."},
    },
)
def submit_feedback(
    payload: FeedbackRequest,
    store: FeedbackStore = Depends(get_feedback_store),
) -> FeedbackResponse:
    """Persist user feedback for an assistant message in SQLite."""
    try:
        saved = store.save_feedback(
            message_id=payload.message_id,
            question=payload.question,
            answer=payload.answer,
            rating=payload.rating,
            comment=payload.comment,
            citations=payload.citations,
        )
    except DuplicateFeedbackError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return FeedbackResponse(**saved)


@app.get(
    "/feedback",
    response_model=List[FeedbackRecord],
    tags=["Feedback"],
    summary="List stored feedback records",
    dependencies=[Depends(verify_api_key)],
)
def list_feedback(
    limit: int = Query(default=100, ge=1, le=500),
    store: FeedbackStore = Depends(get_feedback_store),
) -> List[FeedbackRecord]:
    """Return persisted feedback entries newest first."""
    return [FeedbackRecord(**item) for item in store.list_feedback(limit=limit)]


@app.get(
    "/feedback/summary",
    response_model=FeedbackSummary,
    tags=["Feedback"],
    summary="Get aggregate thumbs-up / thumbs-down counts",
    dependencies=[Depends(verify_api_key)],
)
def get_feedback_summary(
    store: FeedbackStore = Depends(get_feedback_store),
) -> FeedbackSummary:
    """Return aggregate feedback counts."""
    return FeedbackSummary(**store.get_summary())
