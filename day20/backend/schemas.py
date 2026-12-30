"""Pydantic schemas for the Day 20 Streaming & Feedback FastAPI backend.

Reuses Day 13 request/response schemas where appropriate and extends them
cleanly with optional source excerpts, message IDs, streaming flags, and
feedback models without modifying any Day 13 files.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Health check response returned by GET /health."""

    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["ai-studio-bootcamp-day20-api"])
    version: str = Field(..., examples=["1.0.0"])
    pipeline_mode: str = Field(..., examples=["improved"])
    pipeline_loaded: bool = Field(
        ...,
        description="Whether the RAG pipeline is currently loaded in memory.",
    )
    chunks_available: bool = Field(
        ...,
        description="Whether day8/fixed_chunks.json is available on disk.",
    )
    llm_configured: bool = Field(
        ...,
        description="Whether GROQ_API_KEY is configured (health does not require it).",
    )
    streaming_enabled: bool = Field(
        default=True,
        description="Whether SSE streaming is enabled on /ask/stream and /ask.",
    )
    feedback_enabled: bool = Field(
        default=True,
        description="Whether persistent SQLite feedback storage is enabled.",
    )


class AskRequest(BaseModel):
    """Request body for POST /ask and POST /ask/stream."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "question": "How often should the employee handbook be reviewed?",
                    "stream": True,
                }
            ]
        }
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Question to ask against the indexed PDF manuals.",
    )
    stream: bool = Field(
        default=False,
        description="When true on POST /ask, return a Server-Sent Events stream.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace only.")
        return cleaned


class SourceChunk(BaseModel):
    """Metadata for a retrieved document chunk used to ground the answer."""

    source: str = Field(..., examples=["manual1.pdf.pdf"])
    page: int = Field(..., ge=1, examples=[1])
    chunk_id: Optional[Union[int, str]] = Field(default=None, examples=[0])
    dense_score: Optional[float] = Field(default=None, examples=[0.6842])
    rerank_score: Optional[float] = Field(default=None, examples=[4.2156])
    excerpt: Optional[str] = Field(
        default=None,
        description="Real snippet from the retrieved chunk when supplied by the pipeline.",
    )


class RetrievalScores(BaseModel):
    """Top retrieval similarity scores and refusal thresholds."""

    best_dense: Optional[float] = Field(default=None, examples=[0.6842])
    best_rerank: Optional[float] = Field(default=None, examples=[4.2156])
    min_dense_threshold: Optional[float] = Field(default=None, examples=[0.45])
    min_rerank_threshold: Optional[float] = Field(default=None, examples=[0.0])


class AskResponse(BaseModel):
    """Standard JSON response returned by POST /ask (Day 13 compatible)."""

    message_id: str = Field(
        ...,
        description="Unique identifier for this assistant response (used for feedback).",
    )
    answer: str
    status: str
    refused: bool
    blocked: bool
    citations: List[str] = Field(default_factory=list)
    citations_verified: bool
    sources: List[SourceChunk] = Field(default_factory=list)
    retrieval_scores: RetrievalScores = Field(default_factory=RetrievalScores)
    pii_entities_detected: int = Field(default=0, ge=0)
    pipeline: str
    llm_mode: str


class FeedbackRequest(BaseModel):
    """Request body for POST /feedback."""

    message_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique assistant message identifier returned by /ask or /ask/stream.",
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The user question associated with the assistant response.",
    )
    answer: Optional[str] = Field(
        default=None,
        max_length=10000,
        description="Optional assistant answer text for evaluation review.",
    )
    rating: Literal["up", "down"] = Field(
        ...,
        description="Feedback rating: 'up' (thumbs up) or 'down' (thumbs down).",
    )
    comment: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional short user comment.",
    )
    citations: List[str] = Field(
        default_factory=list,
        description="Optional list of citations displayed with the answer.",
    )

    @field_validator("message_id", "question")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned

    @field_validator("comment")
    @classmethod
    def clean_comment(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class FeedbackResponse(BaseModel):
    """Confirmation returned after storing feedback."""

    id: int
    message_id: str
    rating: Literal["up", "down"]
    created_at: str
    status: str = "recorded"


class FeedbackRecord(BaseModel):
    """Stored feedback entry returned by GET /feedback."""

    id: int
    message_id: str
    question: str
    answer: Optional[str] = None
    rating: Literal["up", "down"]
    comment: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    created_at: str


class FeedbackSummary(BaseModel):
    """Aggregate feedback counts returned by GET /feedback/summary."""

    total: int
    thumbs_up: int
    thumbs_down: int
