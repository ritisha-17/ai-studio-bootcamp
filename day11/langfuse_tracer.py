"""Langfuse tracing helper for Day 11 RAG Evaluation.

How it works:
- If LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set in the environment
  (or .env file), traces every RAG run directly to Langfuse Cloud / self-hosted
  using the official Langfuse Python SDK (v5).
- If those keys are NOT set, it automatically falls back to saving structured
  local trace records to `day11/traces_local.jsonl` so every run is still
  completely observable and reproducible without failing or fabricating data.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class RAGTracer:
    """Traces RAG pipeline runs and evaluation scores to Langfuse or local JSONL."""

    def __init__(
        self,
        local_log_path: Path,
        experiment_name: str = "day11-rag-eval",
        enabled_remote: bool = True,
    ) -> None:
        self.local_log_path = Path(local_log_path)
        self.experiment_name = experiment_name
        self.public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        self.secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        self.host = (
            os.getenv("LANGFUSE_BASE_URL")
            or os.getenv("LANGFUSE_HOST")
            or "https://cloud.langfuse.com"
        ).strip()

        self.client = None
        self.mode = "local-jsonl (LANGFUSE keys not set)"

        if enabled_remote and self.public_key and self.secret_key:
            try:
                from langfuse import Langfuse

                self.client = Langfuse(
                    public_key=self.public_key,
                    secret_key=self.secret_key,
                    host=self.host,
                )
                self.mode = f"langfuse-remote ({self.host})"
            except Exception as exc:
                # Never crash evaluation if remote tracing cannot initialize
                self.client = None
                self.mode = f"local-jsonl (langfuse init failed: {type(exc).__name__})"

        # Start a clean local trace file for this run
        self.local_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.local_log_path, "w", encoding="utf-8") as f:
            pass

    def log_rag_run(
        self,
        *,
        sample_id: str,
        question: str,
        expected_answer: str,
        reference_citation: str,
        retrieved_contexts: List[Dict[str, Any]],
        generated_answer: str,
        status: str,
        citations: List[str],
        latency_ms: float,
        scores: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Record one end-to-end RAG run (inputs, contexts, output, scores).

        Returns the trace_id for cross-referencing in CSV/JSON outputs.
        """
        trace_id = uuid.uuid4().hex
        timestamp = datetime.now(timezone.utc).isoformat()
        meta = {
            "sample_id": sample_id,
            "experiment": self.experiment_name,
            "reference_citation": reference_citation,
            "status": status,
            "citations": citations,
            "latency_ms": round(latency_ms, 2),
            **(metadata or {}),
        }

        context_summaries = [
            {
                "rank": idx + 1,
                "source": ch.get("source"),
                "page": ch.get("page"),
                "chunk_id": ch.get("chunk_id"),
                "dense_score": ch.get("dense_score"),
                "rerank_score": ch.get("rerank_score"),
                "text_preview": str(ch.get("text", ""))[:300],
            }
            for idx, ch in enumerate(retrieved_contexts)
        ]

        # Always save a structured local JSONL trace for transparent inspection
        record = {
            "trace_id": trace_id,
            "timestamp": timestamp,
            "tracer_mode": self.mode,
            "name": f"rag-eval-{sample_id}",
            "input": {"question": question},
            "expected_output": expected_answer,
            "retrieved_contexts": context_summaries,
            "output": {"answer": generated_answer},
            "scores": scores,
            "metadata": meta,
        }
        with open(self.local_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Also send to Langfuse Cloud / self-hosted if credentials are configured
        if self.client is not None:
            try:
                with self.client.start_as_current_observation(
                    name=f"rag-eval-{sample_id}",
                    as_type="span",
                    input={"question": question},
                    output={"answer": generated_answer},
                    metadata=meta,
                ) as root_span:
                    remote_trace_id = self.client.get_current_trace_id()
                    if remote_trace_id:
                        trace_id = remote_trace_id

                    # Nested retrieval observation
                    with self.client.start_as_current_observation(
                        name="hybrid-retrieve-rerank",
                        as_type="retriever",
                        input={"question": question},
                        output={"contexts": context_summaries},
                    ):
                        pass

                    # Nested generation observation
                    with self.client.start_as_current_observation(
                        name="answer-generation",
                        as_type="generation",
                        input={"question": question, "num_contexts": len(context_summaries)},
                        output={"answer": generated_answer, "citations": citations},
                        model=meta.get("llm_mode", "extractive-fallback"),
                    ):
                        pass

                    # Attach evaluation metric scores to the trace
                    for metric_name, metric_value in scores.items():
                        self.client.create_score(
                            trace_id=trace_id,
                            name=metric_name,
                            value=float(metric_value),
                            data_type="NUMERIC",
                            comment=f"{self.experiment_name} ({sample_id})",
                        )
                    _ = root_span
            except Exception as exc:
                # Keep evaluation running cleanly even if a network call fails
                error_entry = {
                    "trace_id": trace_id,
                    "sample_id": sample_id,
                    "langfuse_error": f"{type(exc).__name__}: {exc}",
                }
                with open(self.local_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(error_entry, ensure_ascii=False) + "\n")

        return trace_id

    def flush(self) -> None:
        """Flush any buffered traces to Langfuse."""
        if self.client is not None:
            try:
                self.client.flush()
            except Exception:
                pass
