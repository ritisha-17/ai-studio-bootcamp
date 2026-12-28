"""Day 11 - Improved RAG Pipeline (Fix for Weakest Metric: Answer Relevance).

Baseline Diagnosis (`day11/ragas_results_baseline.json`):
- Faithfulness      : 1.0000 (strong - verbatim grounded extraction)
- Context Precision : 0.8852 (strong - Hit@4 = 96.7%, MRR = 0.950)
- Answer Relevance  : 0.7428 (WEAKEST core metric; Expected Answer F1 = 0.3026)

Root Causes Identified from Real Baseline Errors:
1. Single-signal Cross-Encoder sentence selection favored literal keyword
   echoes (e.g., Q08 matched "CHRISTITE HANDBOOK" on the cover page instead of
   page 6 Graduate Attributes).
2. Naive `.` splitting broke numbered/lettered lists (`1.`, `2.`, `a.`, `b.`),
   cutting off answers right after the intro (e.g., Q28 F1 = 0.04).
3. Raw pipe-delimited table duplicates and blank dot-leader lines (`.....`)
   caused duplicate or noisy extracted bullets (e.g., Q14 duplicated MSE duration).

Single Practical Fix Implemented Here (leaves Day 10 untouched):
**Hybrid Dense + Cross-Encoder passage ranking with list-safe splitting:**
- Combines Cross-Encoder probability `sigmoid(logit)` with dense semantic
  cosine similarity (`0.5 * ce_prob + 0.5 * dense_sim`) using the two models
  already loaded by Day 10 (zero extra models or API calls).
- Keeps list items attached to their list intro (`:` / `;`, `1.`, `a.`) without
  over-merging unrelated adjacent headings.
- Strips blank form dot-leaders and raw duplicated pipe tables, and deduplicates
  near-identical passages before attaching verified `[source, page]` citations.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

DAY11_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY11_DIR.parent
DAY10_DIR = REPO_ROOT / "day10"
if str(DAY10_DIR) not in sys.path:
    sys.path.insert(0, str(DAY10_DIR))

from guardrails import sanitize_context_text
from rag import RAGPipeline, REFUSAL_MESSAGE, format_citation


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid to map Cross-Encoder logits to [0, 1]."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _normalize_for_dedup(text: str) -> str:
    """Normalize punctuation and table pipes for duplicate detection."""
    cleaned = text.lower().replace("|", " ")
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _clean_chunk_text(text: str) -> str:
    """Remove dot-leader form lines and raw markdown table dumps."""
    kept_lines = []
    for line in text.splitlines():
        if line.count("|") >= 3:
            continue
        if re.search(r"\.{5,}", line):
            continue
        kept_lines.append(line)
    cleaned = re.sub(r"\s+", " ", " ".join(kept_lines)).strip()
    cleaned = re.sub(
        r"\s+(?=(?:Purpose|Scope|Policy|Review and Updates|Distribution|Definitions|Communication and Training):)",
        "\n",
        cleaned,
    )
    return cleaned.strip()


def _split_list_safe_units(text: str, max_chars: int = 340) -> List[str]:
    """Split chunk text into readable units while keeping list intros + items intact."""
    cleaned = _clean_chunk_text(text)
    if not cleaned:
        return []

    raw_parts: List[str] = []
    for block in re.split(r"\n+", cleaned):
        block = block.strip()
        if not block:
            continue
        # Do NOT split after single-letter/number list markers (`1.`, `a.`, `i.`)
        segs = re.split(
            r"(?<!\b[a-zA-Z0-9])(?<!\b[a-zA-Z0-9]{2})(?<=[.!?])\s+(?=[A-Z•(])",
            block,
        )
        raw_parts.extend(s.strip() for s in segs if s.strip())

    units: List[str] = []
    i = 0
    while i < len(raw_parts):
        curr = raw_parts[i]
        # Only merge forward when the current segment is a list intro (ends with
        # `:` / `;`) or an incomplete marker stub (e.g., ends with `1.` / `a.`)
        while (
            i + 1 < len(raw_parts)
            and (
                curr.endswith((":", ";"))
                or re.search(r"\b(?:\d+|[a-zA-Z])\.$", curr)
            )
            and len(curr) + 1 + len(raw_parts[i + 1]) <= max_chars
        ):
            i += 1
            curr = f"{curr} {raw_parts[i]}"
        if len(curr) >= 25:
            units.append(curr)
        i += 1

    # Also build short 2-sentence adjacent pairs for compact multi-sentence rules
    # (e.g., "Available 9:30 am – 6:30 pm. Maximum 60 pages per book.")
    combined: List[str] = list(units)
    for j in range(len(units) - 1):
        pair = f"{units[j]} {units[j + 1]}"
        if len(pair) <= max_chars:
            combined.append(pair)
    return combined


class ImprovedRAGPipeline(RAGPipeline):
    """Day 11 subclass: Hybrid Dense + Cross-Encoder extractive answer ranking."""

    description = "Day 10 RAGPipeline + hybrid dense/CE list-safe extraction (day11)"

    def _generate_extractive(self, retrieval_query: str, context_chunks: List[dict]) -> str:
        """Rank grounded candidate units using both Cross-Encoder and Dense similarity."""
        candidates: List[Tuple[str, dict]] = []
        seen_keys = set()

        for ch in context_chunks:
            if ch["rerank_score"] < self.min_rerank_score:
                continue
            safe_text = sanitize_context_text(ch["text"])
            for unit in _split_list_safe_units(safe_text, max_chars=340):
                key = _normalize_for_dedup(unit)[:120]
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                candidates.append((unit, ch))

        if not candidates:
            return REFUSAL_MESSAGE

        texts = [unit for unit, _ in candidates]

        # Signal 1: Cross-Encoder relevance probability (sigmoid of logit)
        pairs = [[retrieval_query, unit] for unit in texts]
        ce_logits = self.reranker.predict(pairs)
        ce_probs = [_sigmoid(float(x)) for x in ce_logits]

        # Signal 2: Dense semantic cosine similarity (reuses loaded embedder)
        q_vec = self.embedder.encode(retrieval_query, normalize_embeddings=True, show_progress_bar=False)
        u_vecs = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        dense_sims = [max(0.0, min(1.0, float(s))) for s in (u_vecs @ q_vec)]

        # Combined hybrid score (balanced 50/50)
        scored = [
            (0.5 * ce_p + 0.5 * d_s, ce_p, d_s, unit, ch)
            for ce_p, d_s, (unit, ch) in zip(ce_probs, dense_sims, candidates)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)

        # Pick top 2 non-overlapping grounded units
        selected = []
        selected_norms: List[set] = []
        best_score = scored[0][0]
        cutoff = max(0.35, best_score - 0.25)

        for total, ce_p, d_s, unit, ch in scored:
            if selected and total < cutoff:
                break
            norm_tokens = set(_normalize_for_dedup(unit).split())
            if not norm_tokens:
                continue
            is_dup = any(
                len(norm_tokens & prev) / max(1, min(len(norm_tokens), len(prev))) >= 0.65
                for prev in selected_norms
            )
            if is_dup:
                continue

            selected.append((total, unit, ch))
            selected_norms.append(norm_tokens)
            if len(selected) >= 2:
                break

        if not selected:
            total, _, _, unit, ch = scored[0]
            selected = [(total, unit, ch)]

        lines = []
        for _, unit, ch in selected:
            snippet = unit if len(unit) <= 360 else unit[:357].rstrip() + "..."
            lines.append(f"- {snippet} {format_citation(ch['source'], ch['page'])}")
        return "\n".join(lines)
