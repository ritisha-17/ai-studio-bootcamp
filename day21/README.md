# Day 21 - MediVoice: Voice Pipeline (STT -> LLM -> TTS)

**Signal:** MediVoice  
**Artifact:** Voice pipeline demo + latency table (`latency.md`) + automated test suite

## 1. Day 21 Objective
Build an end-to-end **Speech-to-Text (STT) → Large Language Model (LLM) → Text-to-Speech (TTS)** voice pipeline inside `day21/`, support English and Tamil (including Tamil-English code-mixed speech), handle missing files/keys/API errors cleanly without fake responses, measure each stage's latency in milliseconds across 5 test clips, and verify the pipeline with automated tests.

## 2. What STT, LLM, and TTS Mean
- **STT (Speech-to-Text):** Converts spoken audio (e.g., `.wav`, `.mp3`, `.m4a`) into written text. Here we use **Deepgram's Pre-Recorded Audio REST API** (`POST https://api.deepgram.com/v1/listen`) with `nova-3` (configurable to `nova-2`), supporting `language=en`, `language=ta`, and `language=multi` for code-mixed speech.
- **LLM (Large Language Model):** Understands the transcribed query and generates a helpful, concise, voice-friendly response. This pipeline reuses the repository's existing LLM convention from Days 10–20 (**Groq** `openai/gpt-oss-20b` by default, or **OpenAI** `gpt-4o-mini`) and optionally reuses the Day 10/11/13 grounded RAG backend when `--use-rag` is passed.
- **TTS (Text-to-Speech):** Converts the LLM's text reply back into natural spoken audio saved locally. This pipeline routes English to **Deepgram Aura-2** (`POST https://api.deepgram.com/v1/speak?model=aura-2-asteria-en`, `.mp3`) and Tamil / Indian English (`ta-IN`, `en-IN`) to **Sarvam AI Bulbul** (`POST https://api.sarvam.ai/text-to-speech`, base64-decoded `.wav`).

## 3. Voice Pipeline Architecture
```text
day21/audio/<clip>.wav
        |
        v
[Stage 0: Validation]  exists? non-empty? supported format?
        |
        v
[Stage 1: STT]         Deepgram /v1/listen (nova-3, en / ta / multi)
        |              -> saves outputs/transcripts/<clip_id>.json
        |              -> measures stt_latency_ms via time.perf_counter()
        v
[Stage 2: LLM]         Groq (openai/gpt-oss-20b) or OpenAI (gpt-4o-mini)
        |              -> optional Day 10/11/13 RAG context (--use-rag)
        |              -> MediVoice concise spoken-style system prompt
        |              -> measures llm_latency_ms via time.perf_counter()
        v
[Stage 3: TTS]         Deepgram Aura-2 (en) / Sarvam AI Bulbul (ta-IN, en-IN)
        |              -> saves outputs/audio/<clip_id>_response.{mp3,wav}
        |              -> measures tts_latency_ms via time.perf_counter()
        v
outputs/results.json + latency.md (per-clip table + median latencies)
```

## 4. Installation Instructions
`voice_loop.py` uses Python's standard library (`urllib`, `json`, `base64`, `time`, `statistics`) for HTTP calls and timing, so no heavy packages are required.

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day21
pip install -r requirements.txt
```

## 5. Environment Variable Setup
Copy `.env.example` to `.env` inside `day21/` and add your real API keys locally (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Required variables for live runs:
- `DEEPGRAM_API_KEY` — Deepgram pre-recorded STT (English, Tamil, code-mixed) and English Aura-2 TTS
- `GROQ_API_KEY` — Groq LLM backend (matches Days 10–20; or set `OPENAI_API_KEY`)
- `SARVAM_API_KEY` — Sarvam AI Bulbul TTS for Tamil (`ta-IN`) and code-mixed Tamil replies

## 6. How to Run `voice_loop.py`
Run all 5 clips from `audio/manifest.json` and update `latency.md`:
```powershell
python voice_loop.py --manifest audio/manifest.json --write-latency
```

Run a single clip:
```powershell
python voice_loop.py --clip audio/clip_01_en.wav --clip-id clip_01_en --language en
```

Optional flags:
- `--stt-model nova-2` — override Deepgram model (default: `nova-3`)
- `--llm-provider groq|openai|auto` — select LLM backend
- `--tts-provider deepgram|sarvam|auto` — select TTS backend
- `--use-rag` — enrich the LLM prompt with context from the existing Day 10/11/13 RAG backend (if `day8/fixed_chunks.json` is present)

## 7. How to Add and Test Audio Clips
`audio/manifest.json` defines 5 MediVoice test clips:
- **3 English demo WAV clips included** (`clip_01_en.wav`, `clip_02_en.wav`, `clip_03_en.wav`) — generated locally via Windows SAPI (`audio/generate_demo_clips.py`).
- **2 Tamil / code-mixed slots to record manually** (`clip_04_ta.wav`, `clip_05_ta_en.wav`) — see `audio/README.md` for recording steps and supported formats (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.webm`, `.aac`).

## 8. How Latency Is Measured
Each stage is wrapped independently with `time.perf_counter()` (monotonic high-resolution timer):
- `stt_latency_ms` — HTTP round-trip time for Deepgram `/v1/listen`
- `llm_latency_ms` — HTTP round-trip time for Groq/OpenAI chat completion
- `tts_latency_ms` — HTTP round-trip time for Deepgram `/v1/speak` or Sarvam `/text-to-speech`
- `total_latency_ms` — sum of the 3 stage latencies (`stt + llm + tts`)
- `wall_total_ms` — overall wall-clock time including validation and file I/O
- `median_*_ms` — `statistics.median()` computed across completed clips only

## 9. Latency Table Summary
See [latency.md](latency.md) for the full report generated by `voice_loop.py`.

In the current local environment, no live API keys (`DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `SARVAM_API_KEY`) were configured and the two manual Tamil audio recordings (`clip_04_ta.wav`, `clip_05_ta_en.wav`) are not yet uploaded. Therefore:
- **Live completed clips:** `0 / 5`
- **No latency numbers were fabricated** — `latency.md` records `NOT RUN` and the exact failure reason for each clip.
- Once you add keys to `day21/.env` and add the two Tamil recordings, re-running `python voice_loop.py --manifest audio/manifest.json --write-latency` populates `latency.md` with real measured latencies and medians.

## 10. Tamil and Code-Mixed Transcription Observations
- **Pending live evaluation:** Live Deepgram STT transcripts for `clip_04_ta.wav` (`language=ta`) and `clip_05_ta_en.wav` (`language=multi`) have not been run yet because `DEEPGRAM_API_KEY` and the Tamil recordings are not present in this environment.
- **Design choices for Tamil & Tanglish:**
  - Pure Tamil (`ta` / `ta-IN`) maps to Deepgram `language=ta` for dedicated Tamil transcription.
  - Code-mixed Tamil-English (`ta-en` / `tanglish`) maps to Deepgram `language=multi` under `nova-3` to better handle mid-sentence language switching.
  - TTS routes Tamil and code-mixed clips to **Sarvam AI Bulbul** (`ta-IN`) because Deepgram Aura-2 currently targets English voices.
- After running live clips, compare `expected_text` in `audio/manifest.json` against `outputs/transcripts/<clip_id>.json` and record transliteration, medical-term, or script-switching errors here.

## 11. Tests and Results
Run the full automated test suite:
```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day21
python -m pytest -v
```

Latest verified test run:
- **Result:** `26 passed in 0.26s`
- Verified:
  - Missing file, empty file, unsupported format, and valid WAV validation
  - Language code mapping (`en`, `ta`, `ta-IN`, `ta-en`, `tanglish`)
  - Independent STT stage (Deepgram payload, transcript saving, `multi` code-mixing, empty transcript, malformed JSON, HTTP error mapping)
  - Independent LLM stage (Groq & OpenAI requests, Tamil system instruction, optional RAG context injection, missing API key)
  - Independent TTS stage (Deepgram MP3 write, Sarvam base64 WAV decode, Tamil auto-routing error when `SARVAM_API_KEY` is missing)
  - End-to-end `run_voice_loop()`, stage-failure isolation, median calculation, and honest `latency.md` rendering

## 12. What I Learned
- Keeping STT, LLM, and TTS as separate, typed functions makes each stage easy to test offline, debug quickly, and time accurately with `time.perf_counter()`.
- Language routing matters in multilingual voice apps: English works smoothly on Deepgram STT + Aura-2 TTS, while Tamil and code-mixed Tamil-English benefit from Deepgram `nova-3` (`ta`/`multi`) paired with Sarvam AI Bulbul (`ta-IN`).
- Honest reporting matters: surfacing exact `PipelineStageError` messages and marking unrun API measurements as `NOT RUN` prevents misleading benchmarks and keeps the repo safe from hardcoded keys or fake outputs.
