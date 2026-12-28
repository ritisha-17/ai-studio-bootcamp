# Day 11 – Frontend & Evals (RAGAS + Langfuse Evaluation)

## Overview
Day 11 evaluates the repository's existing RAG pipeline (`day10/rag.py`, reusing `day8/fixed_chunks.json` and Day 9 hybrid retrieval + reranking) using a verified **30-question golden set**, **RAGAS (`0.4.4`)** integration, **Langfuse (`5.3.0`)** tracing, and a measured before-and-after improvement targeting the weakest baseline metric (**Answer Relevance**).

No previous day folders (`day2`–`day10`) were modified.

## Files Created
| File | Purpose |
|---|---|
| `golden_set.csv` | 30 verified questions, expected answers, and `[source, page]` citations across all 3 PDF manuals |
| `langfuse_tracer.py` | Langfuse v5 tracing wrapper with safe local JSONL fallback when credentials are not set |
| `evaluate_rag.py` | Runs baseline or improved RAG on all 30 questions, traces every run, runs RAGAS (when keys exist) + local proxy metrics, and saves CSV/JSON outputs |
| `improved_rag.py` | Subclass of Day 10 `RAGPipeline` implementing hybrid Dense + Cross-Encoder list-safe passage extraction to improve Answer Relevance |
| `ragas_scores_baseline.csv` / `.json` | Genuine baseline evaluation results (unmodified Day 10 pipeline) |
| `ragas_scores_improved.csv` / `.json` | Genuine after-fix evaluation results (`improved_rag.py`) |
| `traces_baseline.jsonl` / `traces_improved.jsonl` | Structured local trace logs (30 traces each) matching the Langfuse trace schema |
| `eval_report.md` | Full evaluation report with setup, golden set details, scores, weakest metric analysis, fix, and before-and-after comparison |
| `requirements.txt` | Minimal additional Day 11 dependencies (`ragas`, `langfuse`, `pandas`, `python-dotenv`) |
| `.env.example` | Safe template for optional API keys (never commit real `.env`) |

## How to Run

From the repository root using the existing `day8/.venv`:

```powershell
# 1. Install Day 11 dependencies (already installed if continuing in this venv)
.\day8\.venv\Scripts\python.exe -m pip install -r day11\requirements.txt

# 2. Run baseline evaluation (unmodified Day 10 pipeline)
.\day8\.venv\Scripts\python.exe day11\evaluate_rag.py --mode baseline

# 3. Run improved evaluation (Day 11 hybrid Dense + CE extraction)
.\day8\.venv\Scripts\python.exe day11\evaluate_rag.py --mode improved
```

## Optional: Configure API Keys Safely (`.env`)
Copy `day11/.env.example` to `.env` (in the repo root or `day11/`) and fill in your keys locally:

```env
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
LANGFUSE_PUBLIC_KEY=pk-lf-your_public_key_here
LANGFUSE_SECRET_KEY=sk-lf-your_secret_key_here
LANGFUSE_HOST=https://cloud.langfuse.com
```

- **Without `OPENAI_API_KEY`:** `evaluate_rag.py` transparently skips official RAGAS LLM-as-judge calls (never fabricates scores) and computes genuine local proxy metrics.
- **Without `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`:** `langfuse_tracer.py` automatically saves structured traces locally to `day11/traces_baseline.jsonl` and `day11/traces_improved.jsonl`.
- **Security:** `.env` is already listed in the repository root `.gitignore`. Never hardcode or commit API keys.
