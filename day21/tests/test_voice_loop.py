"""Tests for Day 21 - MediVoice STT -> LLM -> TTS Voice Pipeline.

Covers:
1. Audio validation (missing file, empty file, unsupported format, valid WAV)
2. Stage 1 STT independently (Deepgram response parsing, transcript save, errors)
3. Stage 2 LLM independently (Groq/OpenAI parsing, Tamil note, RAG reuse, errors)
4. Stage 3 TTS independently (Deepgram binary MP3, Sarvam base64 WAV, routing, errors)
5. End-to-end `run_voice_loop` execution, stage timing, and failure isolation
6. Batch run across 5 clips, median latency calculation, and `latency.md` generation
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.error
import wave
from pathlib import Path
from typing import Dict, Tuple

import pytest

DAY21_DIR = Path(__file__).resolve().parent.parent
if str(DAY21_DIR) not in sys.path:
    sys.path.insert(0, str(DAY21_DIR))

import voice_loop as vl  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_dummy_wav(path: Path, frames: int = 800) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * frames)
    return path


def _fake_deepgram_stt_response(
    transcript: str = "What are common allergy symptoms?",
    confidence: float = 0.98,
    detected_language: str = "en",
    duration: float = 3.2,
) -> Tuple[int, bytes, Dict[str, str]]:
    payload = {
        "metadata": {"request_id": "req-123", "duration": duration},
        "results": {
            "channels": [
                {
                    "detected_language": detected_language,
                    "alternatives": [{"transcript": transcript, "confidence": confidence}],
                }
            ]
        },
    }
    return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}


def _fake_llm_response(text: str = "Rest, hydrate well, and consult a doctor if symptoms persist.") -> Tuple[int, bytes, Dict[str, str]]:
    payload = {"choices": [{"message": {"content": text}}]}
    return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}


def _fake_sarvam_tts_response(audio_bytes: bytes = b"RIFFfakewavdata") -> Tuple[int, bytes, Dict[str, str]]:
    payload = {"request_id": "sarvam-1", "audios": [base64.b64encode(audio_bytes).decode("ascii")]}
    return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}


# ---------------------------------------------------------------------------
# Audio Validation & Language Mapping
# ---------------------------------------------------------------------------
def test_validate_audio_missing_file(tmp_path: Path) -> None:
    with pytest.raises(vl.PipelineStageError, match="not found"):
        vl.validate_audio_file(tmp_path / "does_not_exist.wav")


def test_validate_audio_unsupported_format(tmp_path: Path) -> None:
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio", encoding="utf-8")
    with pytest.raises(vl.PipelineStageError, match="Unsupported audio format"):
        vl.validate_audio_file(bad)


def test_validate_audio_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(vl.PipelineStageError, match="empty"):
        vl.validate_audio_file(empty)


def test_validate_audio_valid_wav(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "sample.wav")
    path, ctype = vl.validate_audio_file(wav)
    assert path == wav
    assert ctype == "audio/wav"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en", "en"),
        ("ta", "ta"),
        ("ta-IN", "ta"),
        ("ta-en", "multi"),
        ("tanglish", "multi"),
    ],
)
def test_normalize_language_for_stt(raw: str, expected: str) -> None:
    assert vl.normalize_language_for_stt(raw) == expected


# ---------------------------------------------------------------------------
# Stage 1: STT Tests
# ---------------------------------------------------------------------------
def test_stt_missing_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _make_dummy_wav(tmp_path / "clip.wav")
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(vl.PipelineStageError, match="DEEPGRAM_API_KEY"):
        vl.transcribe_audio(wav, language="en")


def test_stt_success_and_saves_transcript(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "clip_01_en.wav")
    transcripts_dir = tmp_path / "transcripts"
    captured = {}

    def fake_http(**kwargs):
        captured.update(kwargs)
        return _fake_deepgram_stt_response("Hello doctor, I have a mild fever.")

    res = vl.transcribe_audio(
        wav,
        language="en",
        api_key="test-key",
        transcripts_dir=transcripts_dir,
        clip_id="clip_01_en",
        http_fn=fake_http,
    )
    assert "language=en" in captured["url"]
    assert "model=nova-3" in captured["url"]
    assert res.transcript == "Hello doctor, I have a mild fever."
    assert res.confidence == pytest.approx(0.98)
    assert res.latency_ms >= 0.0
    assert res.transcript_path is not None
    saved = json.loads(Path(res.transcript_path).read_text(encoding="utf-8"))
    assert saved["clip_id"] == "clip_01_en"
    assert saved["transcript"] == res.transcript


def test_stt_tamil_code_mixed_uses_multi(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "clip_05_ta_en.wav")
    captured_url = []

    def fake_http(**kwargs):
        captured_url.append(kwargs["url"])
        return _fake_deepgram_stt_response("Doctor எனக்கு throat pain இருக்கு", detected_language="ta")

    res = vl.transcribe_audio(wav, language="ta-en", api_key="test-key", http_fn=fake_http)
    assert "language=multi" in captured_url[0]
    assert "throat pain" in res.transcript


def test_stt_handles_empty_transcript(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "quiet.wav")
    with pytest.raises(vl.PipelineStageError, match="empty transcript"):
        vl.transcribe_audio(
            wav,
            api_key="test-key",
            http_fn=lambda **_kw: _fake_deepgram_stt_response(transcript="   "),
        )


def test_stt_handles_malformed_json(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "badjson.wav")
    with pytest.raises(vl.PipelineStageError, match="Malformed JSON"):
        vl.transcribe_audio(
            wav,
            api_key="test-key",
            http_fn=lambda **_kw: (200, b"{not-json", {}),
        )


def test_http_request_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_http(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            url="https://api.example.com",
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_http)
    with pytest.raises(vl.PipelineStageError) as exc_info:
        vl._http_request(
            url="https://api.example.com",
            method="POST",
            headers={},
            data=b"{}",
            timeout=5.0,
            stage="stt",
        )
    assert exc_info.value.stage == "stt"
    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False


# ---------------------------------------------------------------------------
# Stage 2: LLM Tests
# ---------------------------------------------------------------------------
def test_llm_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(vl.PipelineStageError, match="No LLM API key"):
        vl.generate_llm_response("How do I treat a cold?")


def test_llm_groq_success_with_rag_context() -> None:
    captured = {}

    def fake_http(**kwargs):
        captured.update(kwargs)
        return _fake_llm_response("Drink warm fluids and rest.")

    res = vl.generate_llm_response(
        "Mild throat pain tips?",
        language="ta-en",
        provider="groq",
        api_key="groq-test",
        use_rag=True,
        rag_fn=lambda _q: ("Gargle warm salt water.", ["handbook, p.2"]),
        http_fn=fake_http,
    )
    assert captured["url"] == vl.GROQ_CHAT_URL
    sent = json.loads(captured["data"].decode("utf-8"))
    assert "Tamil-English" in sent["messages"][0]["content"]
    assert "Gargle warm salt water." in sent["messages"][1]["content"]
    assert res.provider == "groq"
    assert res.used_rag is True
    assert res.rag_sources == ["handbook, p.2"]
    assert res.latency_ms >= 0.0


def test_llm_openai_success() -> None:
    res = vl.generate_llm_response(
        "Fever advice?",
        provider="openai",
        api_key="openai-test",
        http_fn=lambda **_kw: _fake_llm_response("Monitor temperature and hydrate."),
    )
    assert res.provider == "openai"
    assert res.response_text == "Monitor temperature and hydrate."


# ---------------------------------------------------------------------------
# Stage 3: TTS Tests
# ---------------------------------------------------------------------------
def test_tts_missing_keys_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(vl.PipelineStageError, match="No TTS API key"):
        vl.synthesize_speech("Hello", output_audio_dir=tmp_path, clip_id="c1", language="en")


def test_tts_tamil_auto_requires_sarvam_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-key")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(vl.PipelineStageError, match="SARVAM_API_KEY"):
        vl.synthesize_speech("வணக்கம்", output_audio_dir=tmp_path, clip_id="c4", language="ta")


def test_tts_deepgram_saves_mp3(tmp_path: Path) -> None:
    res = vl.synthesize_speech(
        "Stay hydrated.",
        output_audio_dir=tmp_path,
        clip_id="clip_01_en",
        language="en",
        provider="deepgram",
        api_key="dg-test",
        http_fn=lambda **_kw: (200, b"ID3fakemp3data", {}),
    )
    out = Path(res.output_audio_path)
    assert out.exists() and out.suffix == ".mp3"
    assert out.read_bytes() == b"ID3fakemp3data"
    assert res.audio_bytes == len(b"ID3fakemp3data")


def test_tts_sarvam_decodes_base64_wav(tmp_path: Path) -> None:
    res = vl.synthesize_speech(
        "தண்ணீர் நிறைய குடியுங்கள்.",
        output_audio_dir=tmp_path,
        clip_id="clip_04_ta",
        language="ta",
        provider="sarvam",
        api_key="sv-test",
        http_fn=lambda **_kw: _fake_sarvam_tts_response(b"RIFFwavebytes"),
    )
    out = Path(res.output_audio_path)
    assert out.exists() and out.suffix == ".wav"
    assert out.read_bytes() == b"RIFFwavebytes"
    assert res.language == "ta-IN"


# ---------------------------------------------------------------------------
# End-to-End Voice Loop & Latency Report Tests
# ---------------------------------------------------------------------------
def test_run_voice_loop_end_to_end_and_latency_sum(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "clip_01_en.wav")
    out_dir = tmp_path / "outputs"

    def fake_stt(path, **kw):
        return vl.STTResult(
            audio_path=str(path),
            transcript="Allergy symptoms?",
            language=kw["language"],
            detected_language="en",
            confidence=0.99,
            provider="deepgram",
            model="nova-3",
            latency_ms=420.5,
        )

    def fake_llm(text, **kw):
        return vl.LLMResult(
            prompt_text=text,
            response_text="Sneezing and itchy eyes are common.",
            language=kw["language"],
            provider="groq",
            model="openai/gpt-oss-20b",
            latency_ms=310.2,
        )

    def fake_tts(text, output_audio_dir, clip_id, **kw):
        p = output_audio_dir / f"{clip_id}_response.mp3"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mp3")
        return vl.TTSResult(
            output_audio_path=str(p),
            provider="deepgram",
            model="aura-2-asteria-en",
            language=kw["language"],
            audio_bytes=3,
            latency_ms=269.3,
        )

    result = vl.run_voice_loop(
        wav,
        clip_id="clip_01_en",
        language="en",
        outputs_dir=out_dir,
        stt_fn=fake_stt,
        llm_fn=fake_llm,
        tts_fn=fake_tts,
    )
    assert result.status == "completed"
    assert result.total_latency_ms == pytest.approx(1000.0)
    assert result.wall_total_ms is not None and result.wall_total_ms >= 0.0


def test_run_voice_loop_captures_stage_failure(tmp_path: Path) -> None:
    wav = _make_dummy_wav(tmp_path / "clip.wav")

    def failing_stt(*_a, **_kw):
        raise vl.PipelineStageError("stt", "Missing DEEPGRAM_API_KEY")

    result = vl.run_voice_loop(wav, clip_id="c_fail", stt_fn=failing_stt, outputs_dir=tmp_path)
    assert result.status == "failed"
    assert result.error_stage == "stt"
    assert result.total_latency_ms is None


def test_median_latency_and_markdown_generation() -> None:
    mk = lambda cid, lang, s, l, t: vl.VoiceLoopResult(
        clip_id=cid,
        language=lang,
        audio_path=f"audio/{cid}.wav",
        status="completed",
        stt_latency_ms=s,
        llm_latency_ms=l,
        tts_latency_ms=t,
        total_latency_ms=round(s + l + t, 2),
        stt=vl.STTResult(f"{cid}.wav", "hi", lang, lang, 0.9, "deepgram", "nova-3", s),
        llm=vl.LLMResult("hi", "hello", lang, "groq", "openai/gpt-oss-20b", l),
    )
    results = [
        mk("clip_01_en", "en", 400.0, 300.0, 200.0),  # 900
        mk("clip_02_en", "en", 500.0, 350.0, 250.0),  # 1100
        mk("clip_03_en", "en", 450.0, 320.0, 230.0),  # 1000
        mk("clip_04_ta", "ta", 700.0, 400.0, 500.0),  # 1600
        mk("clip_05_ta_en", "ta-en", 650.0, 380.0, 470.0),  # 1500
    ]
    summary = vl.compute_latency_summary(results)
    assert summary["completed_count"] == 5.0
    assert summary["median_total_ms"] == pytest.approx(1100.0)

    md = vl.build_latency_markdown(results)
    assert "| `clip_01_en` | en | 400.0 | 300.0 | 200.0 | 900.0 | completed |" in md
    assert "Median Total latency:** 1100.0 ms" in md


def test_latency_markdown_honest_when_unconfigured() -> None:
    results = [
        vl.VoiceLoopResult(
            clip_id="clip_01_en",
            language="en",
            audio_path="audio/clip_01_en.wav",
            status="failed",
            error_stage="stt",
            error_message="Missing DEEPGRAM_API_KEY",
        )
    ]
    md = vl.build_latency_markdown(results)
    assert "NOT RUN" in md
    assert "no latency numbers were fabricated" in md
