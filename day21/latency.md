# Day 21 - MediVoice Latency Report

_Generated: 2026-12-31 16:42:21 UTC_

## Per-Clip Stage Latency Table

| Clip ID | Language | STT (ms) | LLM (ms) | TTS (ms) | Total (ms) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `clip_01_en` | en | NOT RUN | NOT RUN | NOT RUN | NOT RUN | failed (stt) |
| `clip_02_en` | en | NOT RUN | NOT RUN | NOT RUN | NOT RUN | failed (stt) |
| `clip_03_en` | en | NOT RUN | NOT RUN | NOT RUN | NOT RUN | failed (stt) |
| `clip_04_ta` | ta | NOT RUN | NOT RUN | NOT RUN | NOT RUN | failed (stt) |
| `clip_05_ta_en` | ta-en | NOT RUN | NOT RUN | NOT RUN | NOT RUN | failed (stt) |

## Median Latency Summary

- **Completed clips:** 0 / 5
- **Median STT latency:** NOT RUN ms
- **Median LLM latency:** NOT RUN ms
- **Median TTS latency:** NOT RUN ms
- **Median Total latency:** NOT RUN ms

> **Note:** No live API runs completed in this run, so no latency numbers were fabricated.
> Set `DEEPGRAM_API_KEY`, `GROQ_API_KEY` (or `OPENAI_API_KEY`), and `SARVAM_API_KEY`
> in `day21/.env`, ensure all 5 audio clips exist in `day21/audio/`, and re-run:
> `python voice_loop.py --manifest audio/manifest.json --write-latency`

## Error & Transcript Notes

- **`clip_01_en` (en)**: Failed at `stt` — Missing DEEPGRAM_API_KEY environment variable. Copy day21/.env.example to day21/.env and set DEEPGRAM_API_KEY.
- **`clip_02_en` (en)**: Failed at `stt` — Missing DEEPGRAM_API_KEY environment variable. Copy day21/.env.example to day21/.env and set DEEPGRAM_API_KEY.
- **`clip_03_en` (en)**: Failed at `stt` — Missing DEEPGRAM_API_KEY environment variable. Copy day21/.env.example to day21/.env and set DEEPGRAM_API_KEY.
- **`clip_04_ta` (ta)**: Failed at `stt` — Audio file not found: audio\clip_04_ta.wav. Add the clip or check the manifest path.
- **`clip_05_ta_en` (ta-en)**: Failed at `stt` — Audio file not found: audio\clip_05_ta_en.wav. Add the clip or check the manifest path.
