# Day 10 – RAG v1 and Guardrails

## Overview
Day 10 builds a grounded RAG v1 pipeline directly on top of the repository's existing Day 8 chunks (`day8/fixed_chunks.json`) and Day 9 hybrid retrieval + Cross-Encoder reranking workflow, adding:

- Grounded answers with verified `[source, page]` citations
- Empirically calibrated `"I don't know"` refusal when retrieval evidence is weak
- PII detection and masking with **Microsoft Presidio** (`en_core_web_sm`) before retrieval and LLM input
- Input prompt-injection detection and context delimiter sanitization
- Automated tests across normal questions, off-topic questions, PII masking, and 5 prompt-injection attacks (documented in `guardrails.md`)

## Files
- `rag.py` — Main RAG v1 pipeline and interactive CLI
- `guardrails.py` — Presidio PII masker, prompt-injection detector, context sanitizer, and citation verifier
- `test_rag.py` — Automated test suite (saves real outputs to `test_results.json`)
- `test_results.json` — Raw outputs from running `test_rag.py`
- `guardrails.md` — Guardrail design, thresholds, attack test results, and limitations
- `requirements.txt` — Python dependencies for Day 10

## How to Run

From the repository root using the existing `day8/.venv`:

```powershell
# Install Day 10 dependencies (already installed if continuing in this venv)
.\day8\.venv\Scripts\python.exe -m pip install -r day10\requirements.txt
.\day8\.venv\Scripts\python.exe -m spacy download en_core_web_sm

# Run the automated test suite
.\day8\.venv\Scripts\python.exe day10\test_rag.py

# Ask a single question
.\day8\.venv\Scripts\python.exe day10\rag.py --query "How often should the employee handbook be reviewed?"

# Start the interactive CLI
.\day8\.venv\Scripts\python.exe day10\rag.py
```

## Optional: Enable Groq LLM Generation
By default, if `GROQ_API_KEY` is not set, `rag.py` runs in a transparent `extractive-fallback` mode that returns verbatim sentences from the top reranked chunks with verified `[source, page]` citations.

To enable natural-language synthesis with Groq (matching Day 4), add a `.env` file in the repository root or `day10/`:

```text
GROQ_API_KEY=your_groq_api_key
# Optional override (default: openai/gpt-oss-20b)
GROQ_MODEL=openai/gpt-oss-20b
```
