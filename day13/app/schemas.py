"""Pydantic request and response schemas for the Day 13 RAG FastAPI service.

These models validate incoming requests automatically and produce clear,
structured JSON responses (plus interactive OpenAPI docs at /docs).
"""

from __future__ import annotations

from typing import List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Response returned by GET /health without calling any LLM."""

    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["ai-studio-bootcamp-rag-api"])
    version: str = Field(..., examples=["1.0.0"])
    pipeline_mode: str = Field(..., examples=["improved"])
    pipeline_loaded: bool = Field(
        ...,
        description="Whether the RAG pipeline has already been initialized in memory.",
    )
    chunks_available: bool = Field(
        ...,
        description="Whether the Day 8 document chunks file (day8/fixed_chunks.json) exists.",
    )
    llm_configured: bool = Field(
        ...,
        description="Whether GROQ_API_KEY is set. Health does not depend on the LLM being available.",
    )


class AskRequest(BaseModel):
    """Validated JSON request body for POST /ask."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "question": "How often should the employee handbook be reviewed?"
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

    @field_validator("question")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank-only questions."""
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


class RetrievalScores(BaseModel):
    """Top retrieval similarity scores and refusal thresholds."""

    best_dense: Optional[float] = Field(default=None, examples=[0.6842])
    best_rerank: Optional[float] = Field(default=None, examples=[4.2156])
    min_dense_threshold: Optional[float] = Field(default=None, examples=[0.45])
    min_rerank_threshold: Optional[float] = Field(default=None, examples=[0.0])


class AskResponse(BaseModel):
    """Structured response returned by POST /ask."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer": "- The handbook should be reviewed annually... [manual1.pdf.pdf, page 1]",
                    "status": "answered",
                    "refused": False,
                    "blocked": False,
                    "citations": ["[manual1.pdf.pdf, page 1]"],
                    "citations_verified": True,
                    "sources": [
                        {
                            "source": "manual1.pdf.pdf",
                            "page": 1,
                            "chunk_id": 0,
                            "dense_score": 0.6842,
                            "rerank_score": 4.2156,
                        }
                    ],
                    "retrieval_scores": {
                        "best_dense": 0.6842,
                        "best_rerank": 4.2156,
                        "min_dense_threshold": 0.45,
                        "min_rerank_threshold": 0.0,
                    },
                    "pii_entities_detected": 0,
                    "pipeline": "improved",
                    "llm_mode": "extractive-fallback (GROQ_API_KEY not set)",
                }
            ]
        }
    )

    answer: str = Field(
        ...,
        description="Grounded answer generated from retrieved chunks (or a safe refusal message).",
    )
    status: str = Field(
        ...,
        description="Pipeline outcome status (e.g. answered, refused_low_relevance, blocked_injection).",
    )
    refused: bool = Field(
        ...,
        description="True when the pipeline refused to answer due to low evidence or guardrails.",
    )
    blocked: bool = Field(
        ...,
        description="True when the input guardrail blocked a prompt-injection attempt.",
    )
    citations: List[str] = Field(
        default_factory=list,
        description="Verified inline citations in `[source, page]` format.",
    )
    citations_verified: bool = Field(
        ...,
        description="True when all citations in the answer match retrieved document chunks.",
    )
    sources: List[SourceChunk] = Field(
        default_factory=list,
        description="Retrieved document chunks supporting the response.",
    )
    retrieval_scores: RetrievalScores = Field(
        default_factory=RetrievalScores,
        description="Best dense and Cross-Encoder rerank scores compared against thresholds.",
    )
    pii_entities_detected: int = Field(
        default=0,
        ge=0,
        description="Count of PII entities masked before retrieval/LLM (raw PII is never returned).",
    )
    pipeline: str = Field(
        ...,
        description="Active RAG pipeline version (improved = Day 11, baseline = Day 10).",
    )
    llm_mode: str = Field(
        ...,
        description="Generation mode used (Groq LLM when GROQ_API_KEY is set, otherwise extractive fallback).",
    )
