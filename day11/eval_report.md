# Day 11 – RAG Evaluation Report

> **Signal:** CareVoice, Platform | **Artifact:** Eval report (Demo Friday: knowledge bot)
> **Repository:** `ritisha-17/ai-studio-bootcamp` (`day11/`)

---

## 1. Evaluation Setup

This evaluation directly reuses the repository's existing RAG stack without modifying any Day 1–10 files:

- **Knowledge Corpus (`day8/fixed_chunks.json`):** 531 fixed-size chunks extracted from three PDF manuals:
  - `manual1.pdf.pdf` — Hopeful Horizons Policy & Procedure Manual: Employee Handbook (2 pages, 7 chunks)
  - `manual2.pdf.pdf` — CHRISTITE Handbook 2026–2027 (54 pages, 426 chunks)
  - `manual3.pdf.pdf` — State of Montana SAMPLE Safety Program Manual (18 pages, 98 chunks)
- **Retrieval & Guardrail Pipeline (`day10/rag.py`, reusing Day 9):**
  - Hybrid **BM25 + Dense** (`paraphrase-multilingual-MiniLM-L12-v2`) with Reciprocal Rank Fusion (`RRF_K = 60`, top 20 candidates)
  - **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, top `K = 4` context chunks)
  - Microsoft Presidio PII masking, prompt-injection guardrail, calibrated refusal threshold (`dense >= 0.45`, `rerank >= 0.0`), and `[source, page]` citation verifier
- **Evaluation Harness (`day11/evaluate_rag.py`):**
  - **RAGAS (`ragas==0.4.4`)** integrated via `ragas.metrics.collections` (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithReference`) — automatically runs when `OPENAI_API_KEY` is configured in `.env`.
  - **Local Non-LLM Metrics (executed in this environment):** Because no `OPENAI_API_KEY` or `GROQ_API_KEY` was configured, official LLM-as-judge RAGAS calls were skipped (no scores were fabricated) and genuine, reproducible local metrics were computed on every actual pipeline output:
    - **Faithfulness** *(local grounding proxy)*: Fraction of generated answer claims supported by retrieved chunks (content-token containment `>= 0.70` or cosine similarity `>= 0.65`).
    - **Answer Relevance** *(local semantic proxy)*: Cosine similarity (`paraphrase-multilingual-MiniLM-L12-v2`) between the question and the generated answer (with citation tags removed; `0.0` if wrongly refused).
    - **Context Precision** *(RAGAS reference-aware `Context Precision@4`)*: Standard formula $\frac{\sum_{k=1}^{K} \text{Precision@k} \cdot v_k}{\text{total relevant in top } K}$, where $v_k = 1$ when retrieved chunk $k$ matches the golden set's verified `(source, page)`.
  - **Supporting Diagnostics:** `Hit@4`, `MRR`, `Expected Answer Similarity` (cosine similarity vs. golden answer), `Expected Answer F1` (content-token F1 vs. golden answer), `Citation Verified Rate`, `Citation Exact Match`, and average latency.
- **Generation Mode:** `extractive-fallback (GROQ_API_KEY not set)` — identical to Day 10's verified test runs.
- **Tracing (`day11/langfuse_tracer.py`, `langfuse==5.3.0`):** Full Langfuse v5 OpenTelemetry tracing (`start_as_current_observation` with nested `retriever` and `generation` spans plus `create_score`) is integrated and activates automatically when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set. Without those keys, the exact same structured traces are logged locally to `day11/traces_baseline.jsonl` (30 traces) and `day11/traces_improved.jsonl` (30 traces).

---

## 2. Golden Set Details (`day11/golden_set.csv`)

A 30-question golden evaluation set (`Q01`–`Q30`) was constructed directly from the verified text of the three PDF manuals in `day8/fixed_chunks.json`. Every row includes `id`, `question`, `expected_answer`, `source`, `page`, `reference_citation`, and `category`.

| Source Manual | Questions | Percentage | Example Categories |
|---|---:|---:|---|
| `manual1.pdf.pdf` (Hopeful Horizons Employee Handbook) | 6 | 20% | policy, procedures, governance |
| `manual2.pdf.pdf` (CHRISTITE Student Handbook) | 12 | 40% | institution, academic, library, exams, attendance, conduct |
| `manual3.pdf.pdf` (Montana Safety Program Manual) | 12 | 40% | safety, compliance, training, reporting, policy |
| **Total** | **30** | **100%** | **13 unique categories** |

### Sample Golden Questions

| ID | Question | Expected Source & Page | Category |
|---|---|---|---|
| `Q05` | How often must Hopeful Horizons' employee handbook be reviewed in its entirety? | `[manual1.pdf.pdf, page 1]` | policy |
| `Q12` | What are the photocopy and scanning rules at the CHRIST library? | `[manual2.pdf.pdf, page 11]` | library |
| `Q16` | What is the minimum attendance required for Mid Semester Examinations and End Semester Examinations at CHRIST University? | `[manual2.pdf.pdf, page 29]` | attendance |
| `Q25` | Within what timeframe must employees report work-related injuries or occupational diseases to their supervisors? | `[manual3.pdf.pdf, page 7]` | reporting |
| `Q30` | How recently must fire extinguishers and sprinkler or fire alarm systems be inspected according to the office safety inspection checklist? | `[manual3.pdf.pdf, page 16]` | safety |

---

## 3. Baseline RAGAS Metrics & Scores (Day 10 Pipeline)

Full per-question scores are saved in [`ragas_scores_baseline.csv`](file:///C:/Users/HP/OneDrive/Desktop/ai-studio-bootcamp/day11/ragas_scores_baseline.csv) and [`ragas_results_baseline.json`](file:///C:/Users/HP/OneDrive/Desktop/ai-studio-bootcamp/day11/ragas_results_baseline.json).

> **Honesty Note:** Scores below come from the local non-LLM evaluation mode (`local-proxy (non-LLM, genuine measured scores)`) because no LLM API key was configured. Re-running `evaluate_rag.py` after adding `OPENAI_API_KEY` automatically runs official RAGAS LLM-as-judge scoring.

| Core Metric | Baseline Score (30 Qs) | Interpretation |
|---|---:|---|
| **Faithfulness** *(local grounding proxy)* | **`1.0000`** | Strongest — zero unsupported claims (verbatim extraction) |
| **Context Precision** *(RAGAS-style @4)* | **`0.8852`** | Strong — target page retrieved in top 4 on 29/30 queries |
| **Answer Relevance** *(local semantic proxy)* | **`0.7428`** | **Weakest core metric** |

| Supporting Diagnostic | Baseline Score |
|---|---:|
| Answered / Refused | `30 / 0` |
| Hit@4 | `0.9667` (29 / 30) |
| MRR | `0.9500` |
| Expected Answer Similarity | `0.6180` |
| Expected Answer F1 | `0.3026` |
| Citation Verified Rate | `1.0000` (30 / 30) |
| Citation Exact Match | `0.9333` (28 / 30) |
| Average Latency | `2,440.03 ms` |

---

## 4. Weakest Metric & What It Indicates

- **Weakest Core Metric:** **`Answer Relevance` (`0.7428`)**
- **What it indicates:** Retrieval (`Context Precision = 0.8852`, `Hit@4 = 96.7%`) and grounding (`Faithfulness = 1.0000`) are already strong, meaning the knowledge bot usually finds the right PDF page and does not fabricate facts. The weakest link is **answer selection**: the final response does not always directly or completely answer what the user asked — even when the correct answer is sitting right inside the retrieved chunk.

---

## 5. Analysis of Results

Evaluating the unmodified Day 10 pipeline across 30 real manual questions exposed a clear gap between *retrieval quality* and *answer relevance*. While the hybrid BM25 + dense + Cross-Encoder retriever surfaced the exact golden page for 29 of 30 questions (missing only `Q22`), the baseline extractive fallback returned incomplete or off-target snippets on several items, pulling `Answer Relevance` down to `0.7428` and `Expected Answer F1` down to `0.3026`. Inspecting the lowest-scoring cases revealed three concrete root causes in `day10/rag.py`'s sentence extractor: (1) naive period splitting broke numbered/lettered lists (`1.`, `2.`, `a.`, `b.`), cutting off answers like `Q28` (three safety objectives, `F1 = 0.04`) right after the intro line; (2) Cross-Encoder-only sentence scoring over-weighted literal keyword echoes such as `"CHRISTITE HANDBOOK"`, causing `Q08` to return the cover page (`page 2`, `F1 = 0.00`) instead of the Graduate Attributes on `page 6`; and (3) multi-sentence rules like `Q12` (photocopy & scanning rules, `rel = 0.40`, `F1 = 0.00`) were fragmented so severely that the pipeline returned an unrelated sentence about emailing book purchase suggestions to the librarian.

---

## 6. Practical Fix Implemented (`day11/improved_rag.py`)

Without modifying `day8/`, `day9/`, or `day10/`, I implemented a subclass `ImprovedRAGPipeline` in `day11/improved_rag.py` with **one cohesive fix**: **Hybrid Dense + Cross-Encoder list-safe passage extraction**:

1. **List-safe sentence splitting + compact rule pairing:** Avoids splitting after single-letter/number list markers (`1.`, `a.`, `i.`), merges list intros (`:` / `;`) with their items, and builds short adjacent pairs (`<= 340` chars) so multi-sentence rules stay intact (fixing `Q12` and `Q28`).
2. **Noise filtering & normalized deduplication:** Removes blank fill-in form dot-leaders (`.....`) and duplicated raw pipe-delimited table rows (`| col | col |`), and deduplicates overlapping units.
3. **Hybrid 50/50 sentence reranking:** Replaces Cross-Encoder-only sentence scoring with `0.5 * sigmoid(ce_logit) + 0.5 * dense_cosine_similarity`, reusing the exact two models already loaded in Day 10 (no new models or API costs).

### Iterations Tested During Debugging (Real Observed Runs)

| Iteration | Change Tried | Answer Relevance | Expected Ans Sim | Expected Ans F1 | Takeaway |
|---|---|---:|---:|---:|---|
| Baseline | Unmodified Day 10 `_generate_extractive()` | `0.7428` | `0.6180` | `0.3026` | Weakest metric: `Answer Relevance` |
| Attempt 1 | 3-sentence sliding windows (`max_chars=460`), CE-only | `0.7230` | `0.6307` | `0.3210` | Fixed Q08/Q12/Q28, but bloated windows diluted Q03/Q05 |
| Attempt 2 | Concise list-safe + noise filter, CE-only | `0.7171` | `0.6309` | `0.3776` | Big F1 jump (+24.8%), but Q08 still echoed cover page on CE alone |
| **Final (`improved_rag.py`)** | **Hybrid 50/50 Dense + CE + list-safe splitting + noise filter** | **`0.7478`** | **`0.6414`** | **`0.3333`** | **Best balanced gain across all 3 answer-quality metrics** |

---

## 7. Before-and-After Comparison (30 Golden Questions)

Full improved outputs are saved in [`ragas_scores_improved.csv`](file:///C:/Users/HP/OneDrive/Desktop/ai-studio-bootcamp/day11/ragas_scores_improved.csv) and [`ragas_results_improved.json`](file:///C:/Users/HP/OneDrive/Desktop/ai-studio-bootcamp/day11/ragas_results_improved.json).

| Metric | Baseline (Day 10) | Improved (Day 11) | Delta |
|---|---:|---:|---:|
| **Faithfulness** *(local proxy)* | `1.0000` | `1.0000` | `0.0000` |
| **Answer Relevance** *(local proxy)* | `0.7428` | **`0.7478`** | **`+0.0050`** |
| **Context Precision** *(RAGAS-style @4)* | `0.8852` | `0.8852` | `0.0000` |
| **Expected Answer Similarity** | `0.6180` | **`0.6414`** | **`+0.0234`** |
| **Expected Answer F1** | `0.3026` | **`0.3333`** | **`+0.0307`** |
| Hit@4 | `0.9667` | `0.9667` | `0.0000` |
| MRR | `0.9500` | `0.9500` | `0.0000` |
| Citation Verified Rate | `1.0000` | `1.0000` | `0.0000` |
| Citation Exact Match *(trade-off)* | `0.9333` (28/30) | `0.8333` (25/30) | `-0.1000` |
| Average Latency | `2,440.03 ms` | `3,509.79 ms` | `+1,069.76 ms` |

- Across the 30 questions, **`Answer Relevance` improved on 18/30**, **`Expected Answer F1` improved on 18/30**, and **`Expected Answer Similarity` improved on 16/30**.

### Biggest Individual Question Improvements

| ID | Question (Short) | Answer Relevance (Before → After) | Expected Ans F1 (Before → After) | What Fixed It |
|---|---|---:|---:|---|
| `Q08` | Four domains of Graduate Attributes | `0.57 → 0.78` (`+0.21`) | `0.00 → 0.11` | Dense signal stopped cover-page echo; fixed citation `page 2 → page 6` |
| `Q12` | Library photocopy & scanning rules | `0.40 → 0.55` (`+0.16`) | `0.00 → 0.77` | Compact 2-sentence pairing kept the full rule intact |
| `Q29` | Statutory purpose of MSF | `0.66 → 0.72` (`+0.06`) | `0.40 → 0.40` | Tighter unit selection removed noisy extra sentence |
| `Q04` | Orientation acknowledgement required | `0.75 → 0.80` (`+0.05`) | `0.32 → 0.46` | Returned the exact acknowledgement sentence |
| `Q22` | Headcount threshold for safety program | `0.65 → 0.70` (`+0.05`) | `0.00 → 0.04` | Slightly better grounded summary (still a retrieval miss on `page 5`) |

### Honest Trade-Offs Observed

1. **`Citation Exact Match` dipped (`28/30 → 25/30`):** Capping extracted bullets at 2 (instead of 3) dropped the exact target page on `Q06`, `Q17`, `Q21`, and `Q26` in favor of a closely related page from the same manual within the top-4 retrieved chunks (while gaining `Q08` on `page 6`). **Zero** hallucinated citations occurred (`Citation Verified Rate = 100%`).
2. **Latency increased (`2.44 s → 3.51 s` avg):** Computing dense embeddings for every candidate sentence added ~1.07 s per query on CPU.
3. **One remaining retrieval miss (`Q22`):** `manual3.pdf.pdf page 5` was not in the top-4 retrieved chunks (`Context Precision = 0.00`), showing that retrieval recall/query expansion is the next highest-leverage target after answer extraction.
4. **LLM-as-judge evaluation pending API keys:** Enabling `GROQ_API_KEY` (for natural-language answer synthesis) and `OPENAI_API_KEY` (for official RAGAS LLM-as-judge metrics) plus `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (for live Langfuse dashboards) will allow a full cloud-evaluated rerun with the exact same scripts.
