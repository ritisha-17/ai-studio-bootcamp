"""Local manual loading and grounded keyword search for Day 19 MCP server.

By default, searches Markdown manuals inside `day19/sample_manuals/`.
Optionally, when `USE_DAY8_CHUNKS=true` is set in the environment, also searches
the repository's existing `day8/fixed_chunks.json` in read-only mode (never modifying Day 8).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

DAY19_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DAY19_DIR.parent
DEFAULT_MANUALS_DIR = DAY19_DIR / "sample_manuals"
DAY8_CHUNKS_PATH = REPO_ROOT / "day8" / "fixed_chunks.json"

MAX_QUERY_LENGTH = 500
MAX_RESULTS_LIMIT = 10

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class ManualSection:
    """A searchable section extracted from a real local manual file."""

    source: str
    title: str
    section: str
    content: str
    origin: str = "day19_sample_manuals"


def _tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer with simple stop-word filtering."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [tok for tok in raw_tokens if tok not in _STOP_WORDS and len(tok) > 1]
    return filtered if filtered else raw_tokens


def _parse_markdown_sections(file_path: Path) -> List[ManualSection]:
    """Split a Markdown manual into heading-delimited searchable sections."""
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc_title = file_path.stem.replace("_", " ").title()
    sections: List[ManualSection] = []
    current_heading = "Overview"
    buffer: List[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(
                ManualSection(
                    source=file_path.name,
                    title=doc_title,
                    section=current_heading,
                    content=body,
                )
            )

    for line in lines:
        if line.startswith("# "):
            flush()
            buffer.clear()
            doc_title = line[2:].strip()
            current_heading = "Overview"
        elif line.startswith("## "):
            flush()
            buffer.clear()
            current_heading = line[3:].strip()
        else:
            buffer.append(line)

    flush()
    return sections


def _load_day8_chunks(chunks_path: Path) -> List[ManualSection]:
    """Optionally load Day 8 parsed PDF chunks in read-only mode."""
    if not chunks_path.exists():
        return []
    try:
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(raw, list):
        return []

    loaded: List[ManualSection] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        source = str(item.get("source", "day8_manual"))
        page = item.get("page", "?")
        chunk_id = item.get("chunk_id", "?")
        loaded.append(
            ManualSection(
                source=source,
                title=f"{source} (Page {page})",
                section=f"Page {page}, Chunk {chunk_id}",
                content=text,
                origin="day8_fixed_chunks",
            )
        )
    return loaded


def _use_day8_chunks() -> bool:
    return os.getenv("USE_DAY8_CHUNKS", "false").strip().lower() in {"1", "true", "yes"}


def load_manual_sections(
    manuals_dir: Optional[Path] = None,
    include_day8: Optional[bool] = None,
) -> List[ManualSection]:
    """Load all searchable manual sections from local files."""
    target_dir = Path(manuals_dir) if manuals_dir is not None else DEFAULT_MANUALS_DIR
    sections: List[ManualSection] = []

    if target_dir.exists() and target_dir.is_dir():
        for path in sorted(target_dir.glob("*.md")):
            sections.extend(_parse_markdown_sections(path))
        for path in sorted(target_dir.glob("*.txt")):
            content = path.read_text(encoding="utf-8").strip()
            if content:
                sections.append(
                    ManualSection(
                        source=path.name,
                        title=path.stem.replace("_", " ").title(),
                        section="Full Document",
                        content=content,
                    )
                )

    use_day8 = _use_day8_chunks() if include_day8 is None else include_day8
    if use_day8:
        sections.extend(_load_day8_chunks(DAY8_CHUNKS_PATH))

    return sections


def list_manuals(
    manuals_dir: Optional[Path] = None,
    include_day8: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Return a catalog summary of all available manuals (for the MCP resource)."""
    sections = load_manual_sections(manuals_dir=manuals_dir, include_day8=include_day8)
    grouped: Dict[str, Dict[str, Any]] = {}
    for sec in sections:
        entry = grouped.setdefault(
            sec.source,
            {
                "source": sec.source,
                "title": sec.title,
                "origin": sec.origin,
                "section_count": 0,
                "sections": [],
            },
        )
        entry["section_count"] += 1
        entry["sections"].append(sec.section)
    return list(grouped.values())


def _build_snippet(content: str, query_tokens: List[str], max_chars: int = 380) -> str:
    """Extract a concise, verbatim snippet centered around the first matching line."""
    compact = content.strip()
    if len(compact) <= max_chars:
        return compact

    lines = compact.splitlines()
    match_idx = 0
    for idx, line in enumerate(lines):
        low = line.lower()
        if any(tok in low for tok in query_tokens):
            match_idx = idx
            break

    start_idx = max(0, match_idx - 1)
    snippet = "\n".join(lines[start_idx:]).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return snippet


def search_manual_sections(
    query: str,
    max_results: int = 3,
    manuals_dir: Optional[Path] = None,
    include_day8: Optional[bool] = None,
) -> Dict[str, Any]:
    """Search local manual sections using deterministic keyword relevance scoring.

    Raises:
        ValueError: If `query` is invalid or `max_results` is out of bounds.
    """
    if not isinstance(query, str):
        raise ValueError("Search query must be a string.")

    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty or whitespace.")
    if len(cleaned_query) > MAX_QUERY_LENGTH:
        raise ValueError(f"Search query exceeds maximum length of {MAX_QUERY_LENGTH} characters.")

    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer.")
    if not (1 <= max_results <= MAX_RESULTS_LIMIT):
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}.")

    query_tokens = _tokenize(cleaned_query)
    if not query_tokens:
        raise ValueError("Search query must contain at least one alphanumeric keyword.")

    query_lower = cleaned_query.lower()
    unique_tokens = set(query_tokens)
    sections = load_manual_sections(manuals_dir=manuals_dir, include_day8=include_day8)

    scored: List[tuple[float, ManualSection]] = []
    for sec in sections:
        heading_text = f"{sec.title} {sec.section}".lower()
        body_text = sec.content.lower()
        heading_tokens = set(_tokenize(heading_text))
        body_tokens = _tokenize(body_text)
        body_token_set = set(body_tokens)

        matched_tokens = unique_tokens & (heading_tokens | body_token_set)
        if not matched_tokens:
            continue

        # Score combines coverage of unique query terms, term frequency,
        # heading matches, and exact phrase match.
        score = 0.0
        for tok in matched_tokens:
            if tok in heading_tokens:
                score += 3.0
            tf = body_tokens.count(tok)
            score += min(tf, 5) * 1.0

        coverage = len(matched_tokens) / len(unique_tokens)
        score *= 0.5 + 0.5 * coverage

        if len(query_lower) >= 3 and query_lower in (heading_text + " " + body_text):
            score += 4.0

        scored.append((round(score, 2), sec))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_matches = scored[:max_results]

    results = [
        {
            "source": sec.source,
            "title": sec.title,
            "section": sec.section,
            "origin": sec.origin,
            "score": score,
            "snippet": _build_snippet(sec.content, query_tokens),
        }
        for score, sec in top_matches
    ]

    return {
        "query": cleaned_query,
        "result_count": len(results),
        "total_matches": len(scored),
        "results": results,
        "message": (
            f"Found {len(scored)} matching section(s)."
            if scored
            else "No matching sections were found in the available manuals."
        ),
    }
