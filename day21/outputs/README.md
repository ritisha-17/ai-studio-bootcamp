# Day 21 - Pipeline Outputs (`outputs/`)

When you run `python voice_loop.py --manifest audio/manifest.json --write-latency`, generated artifacts are saved here:

- `outputs/transcripts/<clip_id>.json` – Stage 1 (Deepgram STT) transcript, detected language, confidence, duration, and latency.
- `outputs/audio/<clip_id>_response.mp3` (Deepgram Aura-2) or `.wav` (Sarvam AI Bulbul) – Stage 3 spoken LLM response.
- `outputs/results.json` – Complete batch run summary with per-clip stage latencies, errors (if any), and median latency metrics.

Note: Generated outputs from unconfigured runs reflect real errors (missing API keys or missing Tamil clips) rather than fabricated data.
