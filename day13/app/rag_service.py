"""Service wrapper that reuses the existing Day 10 / Day 11 RAG pipelines.

This module does NOT duplicate retrieval, chunking, guardrails, or citation logic.
Instead, it imports:
- Day 11 `ImprovedRAGPipeline` (default): hybrid Dense + Cross-Encoder list-safe extraction
- Day 10 `RAGPipeline` (optional via `RAG_PIPELINE_MODE=baseline`)
Both reuse Day 8 `fixed_chunks.json`, Day 9 hybrid retrieval + reranking, and
Day 10 Presidio PII masking, prompt-injection defense, and citation verification.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

DAY13_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DAY13_DIR.parent
DAY10_DIR = REPO_ROOT / "day10"
DAY11_DIR = REPO_ROOT / "day11"
DEFAULT_CHUNKS_PATH = REPO_ROOT / "day8" / "fixed_chunks.json"

logger = logging.getLogger("day13.rag_service")

# Ensure existing Day 10 and Day 11 modules can be imported from any working dir
for path in (str(DAY11_DIR), str(DAY10_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


def get_pipeline_mode() -> str:
    """Return configured RAG pipeline mode ('improved' or 'baseline')."""
    mode = os.getenv("RAG_PIPELINE_MODE", "improved").strip().lower()
    return mode if mode in {"improved", "baseline"} else "improved"


def chunks_file_exists() -> bool:
    """Check whether the Day 8 chunks JSON exists without loading heavy models."""
    return DEFAULT_CHUNKS_PATH.exists()


class RAGServiceManager:
    """Thread-safe lazy holder for the singleton RAG pipeline instance."""

    def __init__(self) -> None:
        self._pipeline: Optional[Any] = None
        self._mode: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def loaded_mode(self) -> str:
        return self._mode or get_pipeline_mode()

    def get_pipeline(self) -> Any:
        """Return the loaded RAG pipeline, initializing it once on first use."""
        if self._pipeline is not None:
            return self._pipeline

        with self._lock:
            if self._pipeline is not None:
                return self._pipeline

            mode = get_pipeline_mode()
            logger.info("Initializing existing RAG pipeline (mode=%s)", mode)

            if mode == "baseline":
                from rag import RAGPipeline

                self._pipeline = RAGPipeline()
            else:
                from improved_rag import ImprovedRAGPipeline

                self._pipeline = ImprovedRAGPipeline()

            self._mode = mode
            logger.info(
                "RAG pipeline ready (mode=%s, chunks=%d, llm_mode=%s)",
                mode,
                len(self._pipeline.chunks),
                self._pipeline.llm_mode,
            )
            return self._pipeline

    def reset(self) -> None:
        """Reset cached pipeline (useful in automated tests)."""
        with self._lock:
            self._pipeline = None
            self._mode = None


# Shared singleton used by the FastAPI dependency below
rag_manager = RAGServiceManager()


def get_rag_pipeline() -> Any:
    """FastAPI dependency returning the active RAG pipeline.

    Using Depends(get_rag_pipeline) makes it easy to override the pipeline
    in automated tests with `app.dependency_overrides[get_rag_pipeline]`.
    """
    return rag_manager.get_pipeline()
