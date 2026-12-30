"""Automated tests for the Day 20 Streaming RAG & Feedback FastAPI backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
DAY13_DIR = BACKEND_DIR.parent.parent / "day13"
for _p in (str(BACKEND_DIR), str(DAY13_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.rag_service import get_rag_pipeline, rag_manager  # noqa: E402
from feedback_store import FeedbackStore, get_feedback_store  # noqa: E402
from main import app  # noqa: E402

TEST_API_KEY = "day20-unit-test-key"


def _parse_sse_stream(raw_text: str) -> List[Tuple[str, Dict]]:
    """Parse raw SSE text into a list of `(event_name, json_payload)` tuples."""
    events: List[Tuple[str, Dict]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: List[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class StubRAGPipeline:
    """Deterministic stub matching the Day 10/11 RAGPipeline interface."""

    llm_mode = "stub-test-mode"

    def answer(self, raw_query: str) -> Dict:
        if "off-topic" in raw_query.lower():
            return {
                "status": "refused_low_relevance",
                "blocked": False,
                "refused": True,
                "answer": "I cannot find enough evidence in the manuals to answer this.",
                "citations": [],
                "citations_verified": True,
                "pii_detected": [],
                "retrieval_scores": {
                    "best_dense": 0.12,
                    "best_rerank": -3.4,
                    "min_dense_threshold": 0.45,
                    "min_rerank_threshold": 0.0,
                },
                "retrieved_chunks": [],
                "llm_mode": self.llm_mode,
            }

        return {
            "status": "answered",
            "blocked": False,
            "refused": False,
            "answer": (
                "- The employee handbook is reviewed annually by management. "
                "[manual1.pdf.pdf, page 1]"
            ),
            "citations": ["[manual1.pdf.pdf, page 1]"],
            "citations_verified": True,
            "pii_detected": [],
            "retrieval_scores": {
                "best_dense": 0.7234,
                "best_rerank": 4.5678,
                "min_dense_threshold": 0.45,
                "min_rerank_threshold": 0.0,
            },
            "retrieved_chunks": [
                {
                    "source": "manual1.pdf.pdf",
                    "page": 1,
                    "chunk_id": 0,
                    "dense_score": 0.7234,
                    "rerank_score": 4.5678,
                    "text": "The employee handbook shall be reviewed annually by management.",
                }
            ],
            "llm_mode": self.llm_mode,
        }


class FailingRAGPipeline:
    llm_mode = "stub-error"

    def answer(self, raw_query: str) -> Dict:
        raise RuntimeError("simulated pipeline failure")


@pytest.fixture()
def temp_store(tmp_path: Path) -> FeedbackStore:
    return FeedbackStore(db_path=tmp_path / "test_feedback.db")


@pytest.fixture()
def stub_client(monkeypatch: pytest.MonkeyPatch, temp_store: FeedbackStore):
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("STREAM_DELAY_MS", "0")
    app.dependency_overrides.clear()
    app.dependency_overrides[get_rag_pipeline] = lambda: StubRAGPipeline()
    app.dependency_overrides[get_feedback_store] = lambda: temp_store
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_health_reports_streaming_and_feedback(stub_client: TestClient) -> None:
    res = stub_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["streaming_enabled"] is True
    assert body["feedback_enabled"] is True
    assert body["chunks_available"] is True


def test_ask_json_backward_compatible(stub_client: TestClient) -> None:
    res = stub_client.post(
        "/ask",
        headers={"X-API-Key": TEST_API_KEY},
        json={"question": "How often should the handbook be reviewed?"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["message_id"].startswith("msg_")
    assert body["status"] == "answered"
    assert body["citations"] == ["[manual1.pdf.pdf, page 1]"]
    assert body["sources"][0]["excerpt"] is not None


def test_ask_stream_sse_sequence(stub_client: TestClient) -> None:
    res = stub_client.post(
        "/ask/stream",
        headers={"X-API-Key": TEST_API_KEY, "Accept": "text/event-stream"},
        json={"question": "How often should the handbook be reviewed?"},
    )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]

    events = _parse_sse_stream(res.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "start"
    assert "token" in event_names
    assert "citations" in event_names
    assert event_names[-1] == "done"

    reconstructed = "".join(data["token"] for name, data in events if name == "token")
    assert "employee handbook is reviewed annually" in reconstructed

    citations_evt = next(data for name, data in events if name == "citations")
    assert citations_evt["citations"] == ["[manual1.pdf.pdf, page 1]"]
    assert citations_evt["sources"][0]["page"] == 1


def test_ask_content_negotiation_streams_sse(stub_client: TestClient) -> None:
    res = stub_client.post(
        "/ask",
        headers={"X-API-Key": TEST_API_KEY, "Accept": "text/event-stream"},
        json={"question": "How often should the handbook be reviewed?"},
    )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    events = _parse_sse_stream(res.text)
    assert events[-1][0] == "done"


def test_ask_stream_no_citations_refusal(stub_client: TestClient) -> None:
    res = stub_client.post(
        "/ask/stream",
        headers={"X-API-Key": TEST_API_KEY},
        json={"question": "This is an off-topic question"},
    )
    assert res.status_code == 200
    events = _parse_sse_stream(res.text)
    citations_evt = next(data for name, data in events if name == "citations")
    assert citations_evt["refused"] is True
    assert citations_evt["citations"] == []
    assert citations_evt["sources"] == []


def test_ask_stream_error_event(monkeypatch: pytest.MonkeyPatch, temp_store: FeedbackStore) -> None:
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("STREAM_DELAY_MS", "0")
    app.dependency_overrides[get_rag_pipeline] = lambda: FailingRAGPipeline()
    app.dependency_overrides[get_feedback_store] = lambda: temp_store
    with TestClient(app) as client:
        res = client.post(
            "/ask/stream",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "Trigger error"},
        )
    app.dependency_overrides.clear()

    assert res.status_code == 200
    events = _parse_sse_stream(res.text)
    error_evt = next(data for name, data in events if name == "error")
    assert "internal error" in error_evt["detail"].lower()


def test_feedback_persistence_and_duplicate_prevention(stub_client: TestClient) -> None:
    payload = {
        "message_id": "msg_abc123",
        "question": "How often should the handbook be reviewed?",
        "answer": "Annually.",
        "rating": "up",
        "citations": ["[manual1.pdf.pdf, page 1]"],
    }

    first = stub_client.post(
        "/feedback",
        headers={"X-API-Key": TEST_API_KEY},
        json=payload,
    )
    assert first.status_code == 201
    created = first.json()
    assert created["message_id"] == "msg_abc123"
    assert created["rating"] == "up"
    assert created["created_at"]

    dup = stub_client.post(
        "/feedback",
        headers={"X-API-Key": TEST_API_KEY},
        json=payload,
    )
    assert dup.status_code == 409

    listing = stub_client.get("/feedback", headers={"X-API-Key": TEST_API_KEY})
    assert listing.status_code == 200
    items = listing.json()
    assert len(items) == 1
    assert items[0]["message_id"] == "msg_abc123"

    summary = stub_client.get("/feedback/summary", headers={"X-API-Key": TEST_API_KEY})
    assert summary.status_code == 200
    assert summary.json() == {"total": 1, "thumbs_up": 1, "thumbs_down": 0}


def test_auth_and_validation_guards(stub_client: TestClient) -> None:
    assert stub_client.post("/ask/stream", json={"question": "Hi"}).status_code == 401
    assert (
        stub_client.post(
            "/feedback",
            json={"message_id": "m1", "question": "q", "rating": "up"},
        ).status_code
        == 401
    )
    assert (
        stub_client.post(
            "/feedback",
            headers={"X-API-Key": TEST_API_KEY},
            json={"message_id": "m1", "question": "q", "rating": "invalid"},
        ).status_code
        == 422
    )
    assert (
        stub_client.post(
            "/ask/stream",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "   "},
        ).status_code
        == 422
    )


def test_cors_allows_localhost_3000(stub_client: TestClient) -> None:
    res = stub_client.options(
        "/ask/stream",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type,X-API-Key",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_real_rag_pipeline_stream_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    temp_store: FeedbackStore,
) -> None:
    """Real integration test verifying SSE streaming with Day 11 RAG pipeline."""
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("STREAM_DELAY_MS", "0")
    app.dependency_overrides.clear()
    app.dependency_overrides[get_feedback_store] = lambda: temp_store
    rag_manager.reset()

    with TestClient(app) as client:
        res = client.post(
            "/ask/stream",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "How often should the employee handbook be reviewed?"},
        )
    app.dependency_overrides.clear()

    assert res.status_code == 200
    events = _parse_sse_stream(res.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "start"
    assert "token" in event_names
    assert "citations" in event_names
    assert event_names[-1] == "done"

    citations_evt = next(data for name, data in events if name == "citations")
    assert citations_evt["status"] == "answered"
    assert citations_evt["citations_verified"] is True
    assert len(citations_evt["citations"]) >= 1
    assert len(citations_evt["sources"]) >= 1
