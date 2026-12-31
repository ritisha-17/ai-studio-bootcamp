"""Day 21 - MediVoice STT -> LLM -> TTS Voice Pipeline with Latency Measurement.

Architecture:
    Audio Clip (WAV/MP3/M4A/FLAC/OGG/WEBM)
        |
        v
    [Stage 1: STT]  Deepgram Pre-Recorded Audio REST API (nova-3 / nova-2)
        |           Supports English ("en"), Tamil ("ta"), and code-mixed ("multi")
        v
    [Stage 2: LLM]  Groq (openai/gpt-oss-20b, repo default) or OpenAI (gpt-4o-mini)
        |           Optionally enriches context via existing Day 10/11/13 RAG backend
        v
    [Stage 3: TTS]  Deepgram Aura-2 (English) or Sarvam AI Bulbul (Tamil / en-IN)
        |
        v
    Spoken Audio Output (.mp3 / .wav) + Transcript JSON + Latency Report (latency.md)

Security & honesty guarantees:
- API keys are loaded ONLY from environment variables / `.env` (never hardcoded or logged).
- No fake LLM responses or fabricated latency values are ever returned.
- Missing keys, missing files, unsupported formats, and HTTP errors raise clear
  `PipelineStageError` exceptions with actionable remediation steps.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if python-dotenv is absent
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
DAY21_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY21_DIR.parent
DEFAULT_AUDIO_DIR = DAY21_DIR / "audio"
DEFAULT_MANIFEST_PATH = DEFAULT_AUDIO_DIR / "manifest.json"
DEFAULT_OUTPUTS_DIR = DAY21_DIR / "outputs"
DEFAULT_LATENCY_REPORT = DAY21_DIR / "latency.md"

DEEPGRAM_STT_URL = "https://api.deepgram.com/v1/listen"
DEEPGRAM_TTS_URL = "https://api.deepgram.com/v1/speak"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

DEFAULT_DEEPGRAM_STT_MODEL = "nova-3"
DEFAULT_DEEPGRAM_TTS_MODEL = "aura-2-asteria-en"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_SARVAM_TTS_MODEL = "bulbul:v3"
DEFAULT_SARVAM_SPEAKER = "anushka"
DEFAULT_TIMEOUT_SEC = 30.0

SUPPORTED_AUDIO_CONTENT_TYPES: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".aac": "audio/aac",
}

MEDIVOICE_SYSTEM_PROMPT = (
    "You are MediVoice, a concise, empathetic medical information voice assistant. "
    "Respond in plain, natural sentences suitable for text-to-speech playback "
    "(no markdown tables, bullet characters, or raw URLs). Keep answers under 3 short "
    "sentences. Match the user's language (English, Tamil, or clear Tamil-English if "
    "code-mixed). Do not diagnose conditions or prescribe doses; for severe or urgent "
    "symptoms, advise consulting a licensed doctor or seeking emergency care."
)

logger = logging.getLogger("day21.voice_loop")


# ---------------------------------------------------------------------------
# Exceptions & Data Models
# ---------------------------------------------------------------------------
class PipelineStageError(RuntimeError):
    """Structured error tagged with the pipeline stage that failed."""

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(f"[{stage.upper()}] {message}")
        self.stage = stage
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class STTResult:
    """Output of the Speech-to-Text stage."""

    audio_path: str
    transcript: str
    language: str
    detected_language: Optional[str]
    confidence: Optional[float]
    provider: str
    model: str
    latency_ms: float
    duration_sec: Optional[float] = None
    transcript_path: Optional[str] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    """Output of the LLM generation stage."""

    prompt_text: str
    response_text: str
    language: str
    provider: str
    model: str
    latency_ms: float
    used_rag: bool = False
    rag_sources: List[str] = field(default_factory=list)


@dataclass
class TTSResult:
    """Output of the Text-to-Speech stage."""

    output_audio_path: str
    provider: str
    model: str
    language: str
    audio_bytes: int
    latency_ms: float


@dataclass
class VoiceLoopResult:
    """Complete result record for one clip processed through STT -> LLM -> TTS."""

    clip_id: str
    language: str
    audio_path: str
    status: str  # "completed" | "failed"
    stt: Optional[STTResult] = None
    llm: Optional[LLMResult] = None
    tts: Optional[TTSResult] = None
    stt_latency_ms: Optional[float] = None
    llm_latency_ms: Optional[float] = None
    tts_latency_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    wall_total_ms: Optional[float] = None
    error_stage: Optional[str] = None
    error_message: Optional[str] = None
    notes: str = ""
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Environment & HTTP Helpers
# ---------------------------------------------------------------------------
def load_environment() -> None:
    """Load environment variables from repo root `.env` and `day21/.env`."""
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(DAY21_DIR / ".env", override=False)


def configure_logging(level: Optional[str] = None) -> None:
    """Configure readable console logging without exposing secrets."""
    resolved = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, resolved, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _http_request(
    *,
    url: str,
    method: str,
    headers: Dict[str, str],
    data: Optional[bytes],
    timeout: float,
    stage: str,
) -> Tuple[int, bytes, Dict[str, str]]:
    """Perform an HTTP request using urllib and map errors to PipelineStageError."""
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return status, body, resp_headers
    except urllib.error.HTTPError as exc:
        raw_err = b""
        try:
            raw_err = exc.read()
        except Exception:
            pass
        detail = raw_err.decode("utf-8", errors="replace").strip()
        if len(detail) > 300:
            detail = detail[:300] + "..."
        retryable = exc.code in {408, 429, 500, 502, 503, 504}
        raise PipelineStageError(
            stage,
            f"HTTP {exc.code} error from provider: {detail or exc.reason}",
            status_code=exc.code,
            retryable=retryable,
        ) from exc
    except urllib.error.URLError as exc:
        raise PipelineStageError(
            stage,
            f"Network error contacting provider: {exc.reason}",
            retryable=True,
        ) from exc
    except TimeoutError as exc:
        raise PipelineStageError(
            stage,
            f"Request timed out after {timeout:.1f}s.",
            retryable=True,
        ) from exc


# ---------------------------------------------------------------------------
# Stage 0: Audio Validation
# ---------------------------------------------------------------------------
def validate_audio_file(audio_path: Path | str) -> Tuple[Path, str]:
    """Validate that an audio clip exists, is non-empty, and has a supported format."""
    path = Path(audio_path)
    if not path.exists():
        raise PipelineStageError(
            "stt",
            f"Audio file not found: {path}. Add the clip or check the manifest path.",
        )
    if not path.is_file():
        raise PipelineStageError("stt", f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    content_type = SUPPORTED_AUDIO_CONTENT_TYPES.get(suffix)
    if not content_type:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_CONTENT_TYPES))
        raise PipelineStageError(
            "stt",
            f"Unsupported audio format '{suffix or '<none>'}'. Supported formats: {supported}",
        )

    size = path.stat().st_size
    if size == 0:
        raise PipelineStageError("stt", f"Audio file is empty (0 bytes): {path}")

    return path, content_type


def normalize_language_for_stt(language: str) -> str:
    """Map clip language tags to Deepgram query parameter values."""
    lang = language.strip().lower()
    if lang in {"ta", "ta-in", "tamil"}:
        return "ta"
    if lang in {"ta-en", "ta_en", "tanglish", "multi", "code-mixed", "codemixed"}:
        return "multi"
    if lang in {"en", "en-in", "en-us", "en-gb", "english"}:
        return "en"
    return lang or "en"


def normalize_language_for_sarvam(language: str) -> str:
    """Map clip language tags to Sarvam AI BCP-47 language codes."""
    lang = language.strip().lower()
    if lang in {"ta", "ta-in", "tamil", "ta-en", "ta_en", "tanglish", "multi", "code-mixed"}:
        return "ta-IN"
    return "en-IN"


# ---------------------------------------------------------------------------
# Stage 1: Speech-to-Text (Deepgram Pre-Recorded Audio REST API)
# ---------------------------------------------------------------------------
def transcribe_audio(
    audio_path: Path | str,
    *,
    language: str = "en",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    transcripts_dir: Optional[Path] = None,
    clip_id: Optional[str] = None,
    http_fn: Callable[..., Tuple[int, bytes, Dict[str, str]]] = _http_request,
) -> STTResult:
    """Transcribe a pre-recorded audio file via Deepgram REST API.

    Docs: https://developers.deepgram.com/docs/pre-recorded-audio
    """
    path, content_type = validate_audio_file(audio_path)

    resolved_key = (api_key or os.getenv("DEEPGRAM_API_KEY", "")).strip()
    if not resolved_key:
        raise PipelineStageError(
            "stt",
            "Missing DEEPGRAM_API_KEY environment variable. Copy day21/.env.example "
            "to day21/.env and set DEEPGRAM_API_KEY.",
        )

    resolved_model = (model or os.getenv("DEEPGRAM_STT_MODEL", DEFAULT_DEEPGRAM_STT_MODEL)).strip()
    dg_lang = normalize_language_for_stt(language)

    query_params: Dict[str, str] = {
        "model": resolved_model,
        "language": dg_lang,
        "smart_format": "true",
        "punctuate": "true",
    }
    url = f"{DEEPGRAM_STT_URL}?{urllib.parse.urlencode(query_params)}"
    audio_bytes = path.read_bytes()

    headers = {
        "Authorization": f"Token {resolved_key}",
        "Content-Type": content_type,
    }

    t0 = time.perf_counter()
    _, body, _ = http_fn(
        url=url,
        method="POST",
        headers=headers,
        data=audio_bytes,
        timeout=timeout,
        stage="stt",
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PipelineStageError("stt", f"Malformed JSON from Deepgram STT: {exc}") from exc

    try:
        channel = payload["results"]["channels"][0]
        alt = channel["alternatives"][0]
        transcript = str(alt.get("transcript", "")).strip()
        confidence = alt.get("confidence")
        detected_language = channel.get("detected_language")
        duration = payload.get("metadata", {}).get("duration")
    except (KeyError, IndexError, TypeError) as exc:
        raise PipelineStageError(
            "stt",
            f"Unexpected Deepgram response schema: {exc}",
        ) from exc

    if not transcript:
        raise PipelineStageError(
            "stt",
            "Deepgram returned an empty transcript. Check audio clarity and volume.",
        )

    transcript_path: Optional[str] = None
    if transcripts_dir is not None:
        transcripts_dir.mkdir(parents=True, exist_ok=True)
        name = clip_id or path.stem
        out_file = transcripts_dir / f"{name}.json"
        record = {
            "clip_id": name,
            "audio_path": str(path),
            "language": language,
            "deepgram_language_param": dg_lang,
            "detected_language": detected_language,
            "provider": "deepgram",
            "model": resolved_model,
            "confidence": confidence,
            "duration_sec": duration,
            "latency_ms": round(latency_ms, 2),
            "transcript": transcript,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        transcript_path = str(out_file)

    return STTResult(
        audio_path=str(path),
        transcript=transcript,
        language=language,
        detected_language=detected_language,
        confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
        provider="deepgram",
        model=resolved_model,
        latency_ms=round(latency_ms, 2),
        duration_sec=float(duration) if isinstance(duration, (int, float)) else None,
        transcript_path=transcript_path,
        raw_metadata={"request_id": payload.get("metadata", {}).get("request_id")},
    )


# ---------------------------------------------------------------------------
# Stage 2: LLM Backend (Reuses Repo Convention + Optional Day 10/11/13 RAG)
# ---------------------------------------------------------------------------
def resolve_llm_provider(preferred: str = "auto") -> Tuple[str, str, str, str]:
    """Return (provider, api_key, model, endpoint_url) from environment variables."""
    choice = preferred.strip().lower()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if choice == "groq":
        if not groq_key:
            raise PipelineStageError(
                "llm",
                "GROQ_API_KEY is not set. Set GROQ_API_KEY in day21/.env.",
            )
        return "groq", groq_key, os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL), GROQ_CHAT_URL

    if choice == "openai":
        if not openai_key:
            raise PipelineStageError(
                "llm",
                "OPENAI_API_KEY is not set. Set OPENAI_API_KEY in day21/.env.",
            )
        return "openai", openai_key, os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL), OPENAI_CHAT_URL

    if choice != "auto":
        raise PipelineStageError(
            "llm",
            f"Unknown LLM provider '{preferred}'. Choose 'auto', 'groq', or 'openai'.",
        )

    if groq_key:
        return "groq", groq_key, os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL), GROQ_CHAT_URL
    if openai_key:
        return "openai", openai_key, os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL), OPENAI_CHAT_URL

    raise PipelineStageError(
        "llm",
        "No LLM API key configured. Set GROQ_API_KEY (recommended, matches Days 10-20) "
        "or OPENAI_API_KEY in day21/.env.",
    )


def retrieve_rag_context(query: str) -> Tuple[str, List[str]]:
    """Optionally reuse the existing Day 10/11/13 RAG pipeline for grounding."""
    day13_dir = REPO_ROOT / "day13"
    chunks_path = REPO_ROOT / "day8" / "fixed_chunks.json"
    if not day13_dir.exists() or not chunks_path.exists():
        logger.info("Skipping RAG reuse: day13/ or day8/fixed_chunks.json not present.")
        return "", []

    if str(day13_dir) not in sys.path:
        sys.path.insert(0, str(day13_dir))

    try:
        from app.rag_service import rag_manager  # type: ignore[import-not-found]

        pipeline = rag_manager.get_pipeline()
        rag_result = pipeline.answer(query)
        answer_text = getattr(rag_result, "answer", "") or ""
        citations = getattr(rag_result, "citations", None) or []
        sources = [str(c) for c in citations]
        return answer_text.strip(), sources
    except Exception as exc:
        logger.warning("Existing RAG backend unavailable (%s); continuing with direct LLM.", exc)
        return "", []


def generate_llm_response(
    transcript: str,
    *,
    language: str = "en",
    provider: str = "auto",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    use_rag: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    rag_fn: Callable[[str], Tuple[str, List[str]]] = retrieve_rag_context,
    http_fn: Callable[..., Tuple[int, bytes, Dict[str, str]]] = _http_request,
) -> LLMResult:
    """Send transcribed text to Groq or OpenAI LLM and measure stage latency."""
    cleaned_text = transcript.strip()
    if not cleaned_text:
        raise PipelineStageError("llm", "Cannot send empty transcript to LLM.")

    if api_key and provider.lower() in {"groq", "openai"}:
        resolved_provider = provider.lower()
        resolved_key = api_key.strip()
        if resolved_provider == "groq":
            resolved_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
            endpoint_url = GROQ_CHAT_URL
        else:
            resolved_model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
            endpoint_url = OPENAI_CHAT_URL
    else:
        resolved_provider, resolved_key, default_model, endpoint_url = resolve_llm_provider(provider)
        resolved_model = model or default_model

    rag_context = ""
    rag_sources: List[str] = []
    if use_rag:
        rag_context, rag_sources = rag_fn(cleaned_text)

    lang_note = ""
    lang_lower = language.strip().lower()
    if lang_lower in {"ta", "ta-in", "tamil"}:
        lang_note = "Reply in natural Tamil script suitable for spoken Tamil TTS."
    elif lang_lower in {"ta-en", "ta_en", "tanglish", "multi", "code-mixed"}:
        lang_note = (
            "The speaker used Tamil-English code-mixing. Reply clearly in Tamil "
            "or simple bilingual phrasing suitable for speech playback."
        )
    else:
        lang_note = "Reply in clear, natural English suitable for speech playback."

    system_content = f"{MEDIVOICE_SYSTEM_PROMPT}\n\nLanguage instruction: {lang_note}"
    user_content = cleaned_text
    if rag_context:
        user_content = (
            f"Reference context from existing RAG knowledge base:\n{rag_context}\n\n"
            f"User voice query: {cleaned_text}"
        )

    payload_dict = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3,
        "max_tokens": 220,
    }

    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    _, body, _ = http_fn(
        url=endpoint_url,
        method="POST",
        headers=headers,
        data=json.dumps(payload_dict).encode("utf-8"),
        timeout=timeout,
        stage="llm",
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    try:
        resp_json = json.loads(body.decode("utf-8"))
        response_text = str(resp_json["choices"][0]["message"]["content"]).strip()
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise PipelineStageError(
            "llm",
            f"Unexpected response schema from {resolved_provider}: {exc}",
        ) from exc

    if not response_text:
        raise PipelineStageError("llm", f"{resolved_provider} returned an empty response.")

    return LLMResult(
        prompt_text=cleaned_text,
        response_text=response_text,
        language=language,
        provider=resolved_provider,
        model=resolved_model,
        latency_ms=round(latency_ms, 2),
        used_rag=bool(rag_context),
        rag_sources=rag_sources,
    )


# ---------------------------------------------------------------------------
# Stage 3: Text-to-Speech (Deepgram Aura-2 / Sarvam AI Bulbul)
# ---------------------------------------------------------------------------
def resolve_tts_provider(language: str, preferred: str = "auto") -> str:
    """Choose the best configured TTS provider for the target language."""
    choice = preferred.strip().lower()
    if choice in {"deepgram", "sarvam"}:
        return choice
    if choice != "auto":
        raise PipelineStageError(
            "tts",
            f"Unknown TTS provider '{preferred}'. Choose 'auto', 'deepgram', or 'sarvam'.",
        )

    lang = language.strip().lower()
    is_tamil = lang in {"ta", "ta-in", "tamil", "ta-en", "ta_en", "tanglish", "multi", "code-mixed"}
    has_sarvam = bool(os.getenv("SARVAM_API_KEY", "").strip())
    has_deepgram = bool(os.getenv("DEEPGRAM_API_KEY", "").strip())

    if is_tamil and has_sarvam:
        return "sarvam"
    if is_tamil and not has_sarvam:
        raise PipelineStageError(
            "tts",
            "Tamil/code-mixed TTS requires SARVAM_API_KEY (Sarvam AI Bulbul supports ta-IN). "
            "Set SARVAM_API_KEY in day21/.env or pass --tts-provider deepgram for English fallback.",
        )
    if has_deepgram:
        return "deepgram"
    if has_sarvam:
        return "sarvam"
    raise PipelineStageError(
        "tts",
        "No TTS API key configured. Set DEEPGRAM_API_KEY (English Aura-2) and/or "
        "SARVAM_API_KEY (Tamil & Indian English Bulbul) in day21/.env.",
    )


def synthesize_speech(
    text: str,
    *,
    output_audio_dir: Path,
    clip_id: str,
    language: str = "en",
    provider: str = "auto",
    model: Optional[str] = None,
    speaker: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    http_fn: Callable[..., Tuple[int, bytes, Dict[str, str]]] = _http_request,
) -> TTSResult:
    """Convert text to speech audio using Deepgram Aura-2 or Sarvam AI Bulbul."""
    cleaned = text.strip()
    if not cleaned:
        raise PipelineStageError("tts", "Cannot synthesize empty text.")

    chosen = resolve_tts_provider(language, provider)
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    if chosen == "deepgram":
        resolved_key = (api_key or os.getenv("DEEPGRAM_API_KEY", "")).strip()
        if not resolved_key:
            raise PipelineStageError("tts", "Missing DEEPGRAM_API_KEY for Deepgram TTS.")
        resolved_model = (
            model or os.getenv("DEEPGRAM_TTS_MODEL", DEFAULT_DEEPGRAM_TTS_MODEL)
        ).strip()
        url = f"{DEEPGRAM_TTS_URL}?{urllib.parse.urlencode({'model': resolved_model})}"
        headers = {
            "Authorization": f"Token {resolved_key}",
            "Content-Type": "application/json",
        }
        payload = json.dumps({"text": cleaned}).encode("utf-8")

        t0 = time.perf_counter()
        _, audio_bytes, _ = http_fn(
            url=url,
            method="POST",
            headers=headers,
            data=payload,
            timeout=timeout,
            stage="tts",
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not audio_bytes:
            raise PipelineStageError("tts", "Deepgram TTS returned empty audio bytes.")

        out_path = output_audio_dir / f"{clip_id}_response.mp3"
        out_path.write_bytes(audio_bytes)
        return TTSResult(
            output_audio_path=str(out_path),
            provider="deepgram",
            model=resolved_model,
            language=language,
            audio_bytes=len(audio_bytes),
            latency_ms=round(latency_ms, 2),
        )

    # Sarvam AI Bulbul TTS (supports ta-IN and en-IN)
    resolved_key = (api_key or os.getenv("SARVAM_API_KEY", "")).strip()
    if not resolved_key:
        raise PipelineStageError("tts", "Missing SARVAM_API_KEY for Sarvam AI TTS.")
    resolved_model = (model or os.getenv("SARVAM_TTS_MODEL", DEFAULT_SARVAM_TTS_MODEL)).strip()
    resolved_speaker = (speaker or os.getenv("SARVAM_TTS_SPEAKER", DEFAULT_SARVAM_SPEAKER)).strip()
    sarvam_lang = normalize_language_for_sarvam(language)

    payload_dict: Dict[str, Any] = {
        "inputs": [cleaned],
        "target_language_code": sarvam_lang,
        "speaker": resolved_speaker,
        "model": resolved_model,
    }
    headers = {
        "api-subscription-key": resolved_key,
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    _, body, _ = http_fn(
        url=SARVAM_TTS_URL,
        method="POST",
        headers=headers,
        data=json.dumps(payload_dict).encode("utf-8"),
        timeout=timeout,
        stage="tts",
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    try:
        resp_json = json.loads(body.decode("utf-8"))
        b64_audio = resp_json["audios"][0]
        audio_bytes = base64.b64decode(b64_audio)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
        raise PipelineStageError(
            "tts",
            f"Malformed audio response from Sarvam AI TTS: {exc}",
        ) from exc

    if not audio_bytes:
        raise PipelineStageError("tts", "Sarvam AI TTS decoded empty audio bytes.")

    out_path = output_audio_dir / f"{clip_id}_response.wav"
    out_path.write_bytes(audio_bytes)
    return TTSResult(
        output_audio_path=str(out_path),
        provider="sarvam",
        model=resolved_model,
        language=sarvam_lang,
        audio_bytes=len(audio_bytes),
        latency_ms=round(latency_ms, 2),
    )


# ---------------------------------------------------------------------------
# End-to-End Voice Pipeline
# ---------------------------------------------------------------------------
def run_voice_loop(
    audio_path: Path | str,
    *,
    clip_id: Optional[str] = None,
    language: str = "en",
    stt_model: Optional[str] = None,
    llm_provider: str = "auto",
    llm_model: Optional[str] = None,
    tts_provider: str = "auto",
    tts_model: Optional[str] = None,
    use_rag: bool = False,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    notes: str = "",
    stt_fn: Optional[Callable[..., STTResult]] = None,
    llm_fn: Optional[Callable[..., LLMResult]] = None,
    tts_fn: Optional[Callable[..., TTSResult]] = None,
) -> VoiceLoopResult:
    """Run STT -> LLM -> TTS for a single audio clip and record stage latencies."""
    path = Path(audio_path)
    resolved_clip_id = clip_id or path.stem
    transcripts_dir = outputs_dir / "transcripts"
    audio_out_dir = outputs_dir / "audio"

    run_stt = stt_fn or transcribe_audio
    run_llm = llm_fn or generate_llm_response
    run_tts = tts_fn or synthesize_speech

    wall_start = time.perf_counter()
    stt_res: Optional[STTResult] = None
    llm_res: Optional[LLMResult] = None
    tts_res: Optional[TTSResult] = None

    try:
        logger.info("[%s] Stage 1/3 STT start (%s, lang=%s)", resolved_clip_id, path.name, language)
        stt_res = run_stt(
            path,
            language=language,
            model=stt_model,
            timeout=timeout,
            transcripts_dir=transcripts_dir,
            clip_id=resolved_clip_id,
        )
        logger.info("[%s] STT done in %.1f ms", resolved_clip_id, stt_res.latency_ms)

        logger.info("[%s] Stage 2/3 LLM start (provider=%s, rag=%s)", resolved_clip_id, llm_provider, use_rag)
        llm_res = run_llm(
            stt_res.transcript,
            language=language,
            provider=llm_provider,
            model=llm_model,
            use_rag=use_rag,
            timeout=timeout,
        )
        logger.info("[%s] LLM done in %.1f ms", resolved_clip_id, llm_res.latency_ms)

        logger.info("[%s] Stage 3/3 TTS start (provider=%s)", resolved_clip_id, tts_provider)
        tts_res = run_tts(
            llm_res.response_text,
            output_audio_dir=audio_out_dir,
            clip_id=resolved_clip_id,
            language=language,
            provider=tts_provider,
            model=tts_model,
            timeout=timeout,
        )
        logger.info("[%s] TTS done in %.1f ms -> %s", resolved_clip_id, tts_res.latency_ms, tts_res.output_audio_path)

        total_ms = round(stt_res.latency_ms + llm_res.latency_ms + tts_res.latency_ms, 2)
        wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 2)
        return VoiceLoopResult(
            clip_id=resolved_clip_id,
            language=language,
            audio_path=str(path),
            status="completed",
            stt=stt_res,
            llm=llm_res,
            tts=tts_res,
            stt_latency_ms=stt_res.latency_ms,
            llm_latency_ms=llm_res.latency_ms,
            tts_latency_ms=tts_res.latency_ms,
            total_latency_ms=total_ms,
            wall_total_ms=wall_ms,
            notes=notes,
        )
    except PipelineStageError as exc:
        wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 2)
        logger.error("[%s] Failed at stage '%s': %s", resolved_clip_id, exc.stage, exc.message)
        return VoiceLoopResult(
            clip_id=resolved_clip_id,
            language=language,
            audio_path=str(path),
            status="failed",
            stt=stt_res,
            llm=llm_res,
            tts=tts_res,
            stt_latency_ms=stt_res.latency_ms if stt_res else None,
            llm_latency_ms=llm_res.latency_ms if llm_res else None,
            tts_latency_ms=tts_res.latency_ms if tts_res else None,
            total_latency_ms=None,
            wall_total_ms=wall_ms,
            error_stage=exc.stage,
            error_message=exc.message,
            notes=notes,
        )


def compute_latency_summary(results: List[VoiceLoopResult]) -> Dict[str, Optional[float]]:
    """Compute median latencies across completed runs only."""
    completed = [r for r in results if r.status == "completed" and r.total_latency_ms is not None]
    if not completed:
        return {
            "completed_count": 0.0,
            "total_count": float(len(results)),
            "median_stt_ms": None,
            "median_llm_ms": None,
            "median_tts_ms": None,
            "median_total_ms": None,
        }
    return {
        "completed_count": float(len(completed)),
        "total_count": float(len(results)),
        "median_stt_ms": round(statistics.median(r.stt_latency_ms for r in completed if r.stt_latency_ms is not None), 2),
        "median_llm_ms": round(statistics.median(r.llm_latency_ms for r in completed if r.llm_latency_ms is not None), 2),
        "median_tts_ms": round(statistics.median(r.tts_latency_ms for r in completed if r.tts_latency_ms is not None), 2),
        "median_total_ms": round(statistics.median(r.total_latency_ms for r in completed if r.total_latency_ms is not None), 2),
    }


def _fmt_ms(val: Optional[float]) -> str:
    return f"{val:.1f}" if val is not None else "NOT RUN"


def build_latency_markdown(results: List[VoiceLoopResult]) -> str:
    """Render `latency.md` with honest measured values (never fabricated)."""
    summary = compute_latency_summary(results)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Day 21 - MediVoice Latency Report",
        "",
        f"_Generated: {timestamp}_",
        "",
        "## Per-Clip Stage Latency Table",
        "",
        "| Clip ID | Language | STT (ms) | LLM (ms) | TTS (ms) | Total (ms) | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        status_label = "completed" if r.status == "completed" else f"failed ({r.error_stage})"
        lines.append(
            f"| `{r.clip_id}` | {r.language} | {_fmt_ms(r.stt_latency_ms)} | "
            f"{_fmt_ms(r.llm_latency_ms)} | {_fmt_ms(r.tts_latency_ms)} | "
            f"{_fmt_ms(r.total_latency_ms)} | {status_label} |"
        )

    completed_n = int(summary["completed_count"] or 0)
    total_n = int(summary["total_count"] or 0)
    lines.extend(
        [
            "",
            "## Median Latency Summary",
            "",
            f"- **Completed clips:** {completed_n} / {total_n}",
            f"- **Median STT latency:** {_fmt_ms(summary['median_stt_ms'])} ms",
            f"- **Median LLM latency:** {_fmt_ms(summary['median_llm_ms'])} ms",
            f"- **Median TTS latency:** {_fmt_ms(summary['median_tts_ms'])} ms",
            f"- **Median Total latency:** {_fmt_ms(summary['median_total_ms'])} ms",
            "",
        ]
    )

    if completed_n == 0:
        lines.extend(
            [
                "> **Note:** No live API runs completed in this run, so no latency numbers were fabricated.",
                "> Set `DEEPGRAM_API_KEY`, `GROQ_API_KEY` (or `OPENAI_API_KEY`), and `SARVAM_API_KEY`",
                "> in `day21/.env`, ensure all 5 audio clips exist in `day21/audio/`, and re-run:",
                "> `python voice_loop.py --manifest audio/manifest.json --write-latency`",
                "",
            ]
        )

    lines.extend(["## Error & Transcript Notes", ""])
    for r in results:
        if r.status == "completed" and r.stt and r.llm:
            lines.append(f"- **`{r.clip_id}` ({r.language})**: Transcript: \"{r.stt.transcript}\"")
        else:
            lines.append(
                f"- **`{r.clip_id}` ({r.language})**: Failed at `{r.error_stage}` — {r.error_message}"
            )
    lines.append("")
    return "\n".join(lines)


def write_latency_report(results: List[VoiceLoopResult], report_path: Path = DEFAULT_LATENCY_REPORT) -> Path:
    """Write the markdown latency table to disk."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_latency_markdown(results), encoding="utf-8")
    return report_path


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load the test clip manifest JSON."""
    if not manifest_path.exists():
        raise PipelineStageError("stt", f"Manifest file not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise PipelineStageError("stt", f"Manifest must be a non-empty JSON list: {manifest_path}")
    return data


def run_batch(
    manifest_path: Path,
    *,
    llm_provider: str = "auto",
    tts_provider: str = "auto",
    stt_model: Optional[str] = None,
    use_rag: bool = False,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> List[VoiceLoopResult]:
    """Run all clips listed in a manifest JSON file and save `outputs/results.json`."""
    entries = load_manifest(manifest_path)
    base_dir = manifest_path.parent
    results: List[VoiceLoopResult] = []

    for entry in entries:
        clip_id = str(entry["clip_id"])
        language = str(entry.get("language", "en"))
        rel_file = str(entry["file"])
        audio_path = Path(rel_file) if Path(rel_file).is_absolute() else base_dir / rel_file
        notes = str(entry.get("notes", ""))
        result = run_voice_loop(
            audio_path,
            clip_id=clip_id,
            language=language,
            stt_model=stt_model,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            use_rag=use_rag,
            outputs_dir=outputs_dir,
            timeout=timeout,
            notes=notes,
        )
        results.append(result)

    outputs_dir.mkdir(parents=True, exist_ok=True)
    results_file = outputs_dir / "results.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": compute_latency_summary(results),
        "results": [r.to_dict() for r in results],
    }
    results_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved batch results to %s", results_file)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Day 21 MediVoice STT -> LLM -> TTS Voice Pipeline",
    )
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--clip", type=str, help="Path to a single audio clip to process.")
    source.add_argument(
        "--manifest",
        type=str,
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to manifest JSON listing test clips (default: audio/manifest.json).",
    )
    parser.add_argument("--clip-id", type=str, default=None, help="Clip ID label when using --clip.")
    parser.add_argument("--language", type=str, default="en", help="Language code for --clip (en, ta, ta-en).")
    parser.add_argument("--stt-model", type=str, default=None, help="Deepgram STT model (nova-3, nova-2).")
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="auto",
        choices=["auto", "groq", "openai"],
        help="LLM backend provider (default: auto).",
    )
    parser.add_argument(
        "--tts-provider",
        type=str,
        default="auto",
        choices=["auto", "deepgram", "sarvam"],
        help="TTS backend provider (default: auto).",
    )
    parser.add_argument(
        "--use-rag",
        action="store_true",
        help="Optionally retrieve context from Day 10/11/13 RAG backend before LLM call.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR),
        help="Directory to write transcripts, audio outputs, and results.json.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("VOICE_REQUEST_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC)),
        help="HTTP timeout in seconds per API call.",
    )
    parser.add_argument(
        "--write-latency",
        action="store_true",
        help="Write/overwrite day21/latency.md with results from this run.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    # Safely handle Tamil Unicode output on Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    load_environment()
    configure_logging()
    args = build_parser().parse_args(argv)
    outputs_dir = Path(args.outputs_dir)

    if args.clip:
        results = [
            run_voice_loop(
                args.clip,
                clip_id=args.clip_id,
                language=args.language,
                stt_model=args.stt_model,
                llm_provider=args.llm_provider,
                tts_provider=args.tts_provider,
                use_rag=args.use_rag,
                outputs_dir=outputs_dir,
                timeout=args.timeout,
            )
        ]
    else:
        results = run_batch(
            Path(args.manifest),
            llm_provider=args.llm_provider,
            tts_provider=args.tts_provider,
            stt_model=args.stt_model,
            use_rag=args.use_rag,
            outputs_dir=outputs_dir,
            timeout=args.timeout,
        )

    if args.write_latency:
        report_path = write_latency_report(results, DEFAULT_LATENCY_REPORT)
        logger.info("Wrote latency report to %s", report_path)

    summary = compute_latency_summary(results)
    completed = int(summary["completed_count"] or 0)
    print(f"\nCompleted {completed}/{len(results)} clips.")
    if summary["median_total_ms"] is not None:
        print(
            f"Median latencies -> STT: {summary['median_stt_ms']:.1f} ms | "
            f"LLM: {summary['median_llm_ms']:.1f} ms | "
            f"TTS: {summary['median_tts_ms']:.1f} ms | "
            f"Total: {summary['median_total_ms']:.1f} ms"
        )
    return 0 if completed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
