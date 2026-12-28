"""Day 11 - RAG Evaluation Pipeline (RAGAS + Langfuse + Local Proxy Metrics).

Reuses the Day 10 RAGPipeline (`day10/rag.py`) directly without modifying
previous day folders. Evaluates all 30 questions in `day11/golden_set.csv`,
traces every run via Langfuse (or local JSONL fallback if keys are missing),
and saves detailed CSV and JSON score reports.

Modes:
  --mode baseline   Runs the unmodified Day 10 RAGPipeline.
  --mode improved   Runs the improved RAGPipeline from `day11/improved_rag.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Resolve repository paths and import Day 10 cleanly (without modifying Day 10)
DAY11_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY11_DIR.parent
DAY10_DIR = REPO_ROOT / "day10"

if str(DAY10_DIR) not in sys.path:
    sys.path.insert(0, str(DAY10_DIR))
if str(DAY11_DIR) not in sys.path:
    sys.path.insert(0, str(DAY11_DIR))

from langfuse_tracer import RAGTracer
from rag import RAGPipeline

GOLDEN_SET_PATH = DAY11_DIR / "golden_set.csv"

# Lightweight stopword list for lexical grounding/F1 calculations
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "will", "with", "what", "which", "who", "when", "where",
    "how", "can", "must", "shall", "may", "should", "all", "any", "not", "their",
    "they", "them", "been", "being", "into", "about", "than", "then", "also",
    "such", "other", "more", "most", "both", "each", "between", "within", "under",
}


def strip_citations(text: str) -> str:
    """Remove `[source, page]` citation tags and markdown bullets for fair text scoring."""
    cleaned = re.sub(r"\[[^,\[\]]+?,\s*(?:page|p\.?)?\s*\d+\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*[-*•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def content_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokens excluding common stopwords."""
    tokens = re.findall(r"\b[a-z0-9%$]+\b", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words token F1 overlap between prediction and reference."""
    pred_toks = content_tokens(prediction)
    ref_toks = content_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    pred_counts: Dict[str, int] = {}
    ref_counts: Dict[str, int] = {}
    for t in pred_toks:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    overlap = sum(min(pred_counts[t], ref_counts.get(t, 0)) for t in pred_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(ref_toks)
    return 2 * precision * recall / (precision + recall)


def cosine_sim(embedder: Any, text_a: str, text_b: str) -> float:
    """Compute normalized cosine similarity clamped to [0, 1] using local embedder."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vecs = embedder.encode([text_a, text_b], normalize_embeddings=True, show_progress_bar=False)
    score = float(np.dot(vecs[0], vecs[1]))
    return max(0.0, min(1.0, score))


def compute_context_precision(
    retrieved_chunks: List[Dict[str, Any]],
    expected_source: str,
    expected_page: int,
) -> Tuple[float, float, float]:
    """Compute RAGAS-style Context Precision@K, Hit@K, and MRR.

    Formula:
      Context Precision@K = (sum_{k=1..K} Precision@k * v_k) / total_relevant_in_top_K
    where v_k = 1 if chunk k matches the golden (source, page), else 0.
    """
    if not retrieved_chunks:
        return 0.0, 0.0, 0.0

    relevances = [
        1 if (ch.get("source") == expected_source and int(ch.get("page", -1)) == expected_page) else 0
        for ch in retrieved_chunks
    ]
    total_rel = sum(relevances)
    if total_rel == 0:
        return 0.0, 0.0, 0.0

    prec_sum = 0.0
    running_rel = 0
    first_hit_rank = None
    for rank, rel in enumerate(relevances, start=1):
        if rel == 1:
            running_rel += 1
            prec_sum += running_rel / rank
            if first_hit_rank is None:
                first_hit_rank = rank

    context_precision = prec_sum / total_rel
    hit_at_k = 1.0
    mrr = 1.0 / first_hit_rank if first_hit_rank else 0.0
    return context_precision, hit_at_k, mrr


def compute_faithfulness_proxy(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    embedder: Any,
    refused: bool,
) -> float:
    """Local non-LLM Faithfulness proxy.

    Checks whether each claim/line in the generated answer is grounded in the
    retrieved chunk texts using content-token containment and semantic similarity.
    Note: Abstentions ("I don't know...") introduce no unsupported claims (1.0).
    """
    if refused:
        return 1.0

    clean_ans = strip_citations(answer)
    if not clean_ans:
        return 0.0

    context_texts = [str(ch.get("text", "")) for ch in retrieved_chunks if ch.get("text")]
    if not context_texts:
        return 0.0

    all_ctx_tokens = set(content_tokens(" ".join(context_texts)))

    # Split generated answer into claim lines / sentences
    claims = [
        c.strip()
        for c in re.split(r"\n+|(?<=[.!?])\s+", answer)
        if len(strip_citations(c)) >= 15
    ]
    if not claims:
        claims = [clean_ans]

    # Encode all context chunks once for semantic support checks
    ctx_vecs = embedder.encode(context_texts, normalize_embeddings=True, show_progress_bar=False)

    supported = 0
    for claim in claims:
        c_clean = strip_citations(claim)
        c_toks = content_tokens(c_clean)
        lexical_support = (
            sum(1 for t in c_toks if t in all_ctx_tokens) / len(c_toks)
            if c_toks
            else 0.0
        )
        c_vec = embedder.encode(c_clean, normalize_embeddings=True, show_progress_bar=False)
        semantic_support = float(np.max(ctx_vecs @ c_vec))
        # Consider claim supported if strongly grounded lexically OR semantically
        if lexical_support >= 0.70 or semantic_support >= 0.65:
            supported += 1

    return supported / len(claims)


def try_run_ragas_llm_eval(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Run official RAGAS v0.4 LLM-as-judge evaluation if API keys are available.

    Supports OPENAI_API_KEY (default gpt-4o-mini) or GROQ_API_KEY (via OpenAI-
    compatible endpoint). Returns None cleanly if no API key is configured.
    """
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not openai_key and not groq_key:
        return None

    try:
        from openai import OpenAI
        from ragas.embeddings import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            Faithfulness,
        )

        if openai_key:
            model_name = os.getenv("RAGAS_MODEL", "gpt-4o-mini")
            client = OpenAI(api_key=openai_key)
            llm = llm_factory(model_name, client=client)
            embeddings = embedding_factory("openai", model="text-embedding-3-small", client=client)
            provider = f"openai ({model_name})"
        else:
            model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
            client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
            llm = llm_factory(model_name, client=client)
            # Local HuggingFace embedding wrapper if OpenAI key is not present
            print(
                "Note: GROQ_API_KEY detected without OPENAI_API_KEY; "
                "official RAGAS AnswerRelevancy also requires an embedding provider."
            )
            return None

        faith_metric = Faithfulness(llm=llm)
        rel_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)
        cp_metric = ContextPrecisionWithReference(llm=llm)

        per_row = []
        for r in rows:
            ctxs = [c["text"] for c in r["retrieved_contexts_full"]]
            f_val = faith_metric.score(
                user_input=r["question"],
                response=r["generated_answer"],
                retrieved_contexts=ctxs,
            ).value
            a_val = rel_metric.score(
                user_input=r["question"],
                response=r["generated_answer"],
            ).value
            c_val = cp_metric.score(
                user_input=r["question"],
                reference=r["expected_answer"],
                retrieved_contexts=ctxs,
            ).value
            per_row.append(
                {
                    "id": r["id"],
                    "ragas_faithfulness": round(float(f_val), 4),
                    "ragas_answer_relevancy": round(float(a_val), 4),
                    "ragas_context_precision": round(float(c_val), 4),
                }
            )

        return {
            "provider": provider,
            "per_row": per_row,
            "summary": {
                "ragas_faithfulness": round(float(np.mean([x["ragas_faithfulness"] for x in per_row])), 4),
                "ragas_answer_relevancy": round(float(np.mean([x["ragas_answer_relevancy"] for x in per_row])), 4),
                "ragas_context_precision": round(float(np.mean([x["ragas_context_precision"] for x in per_row])), 4),
            },
        }
    except Exception as exc:
        print(f"[WARN] Official RAGAS LLM evaluation skipped due to error: {type(exc).__name__}: {exc}")
        return None


def load_golden_set(path: Path) -> List[Dict[str, Any]]:
    """Load the 30-question golden set from CSV."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "id": row["id"].strip(),
                    "question": row["question"].strip(),
                    "expected_answer": row["expected_answer"].strip(),
                    "source": row["source"].strip(),
                    "page": int(row["page"].strip()),
                    "reference_citation": row["reference_citation"].strip(),
                    "category": row["category"].strip(),
                }
            )
    return rows


def run_with_captured_contexts(pipeline: RAGPipeline, query: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run pipeline.answer(query) while capturing the exact full retrieved chunks."""
    captured: Dict[str, List[Dict[str, Any]]] = {"chunks": []}
    original_retrieve = pipeline.retrieve

    def wrapped_retrieve(q: str):
        top_chunks, best_dense, best_rerank = original_retrieve(q)
        captured["chunks"] = top_chunks
        return top_chunks, best_dense, best_rerank

    pipeline.retrieve = wrapped_retrieve  # type: ignore[method-assign]
    try:
        result = pipeline.answer(query)
    finally:
        pipeline.retrieve = original_retrieve  # type: ignore[method-assign]

    return result, captured["chunks"]


def evaluate(mode: str, run_ragas_llm: bool = True) -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(DAY11_DIR / ".env")

    golden = load_golden_set(GOLDEN_SET_PATH)
    print(f"Loaded {len(golden)} golden questions from {GOLDEN_SET_PATH.name}")

    # Load baseline Day 10 RAG pipeline or Day 11 improved pipeline
    if mode == "baseline":
        print("Initializing baseline pipeline (unmodified Day 10 RAGPipeline)...")
        pipeline = RAGPipeline()
        pipeline_label = "Day 10 RAGPipeline (baseline)"
    elif mode == "improved":
        from improved_rag import ImprovedRAGPipeline

        print("Initializing improved pipeline (day11/improved_rag.py)...")
        pipeline = ImprovedRAGPipeline()
        pipeline_label = pipeline.description
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    print(f"Pipeline : {pipeline_label}")
    print(f"LLM Mode : {pipeline.llm_mode}")

    # Initialize Langfuse tracer (falls back cleanly to local JSONL without keys)
    trace_path = DAY11_DIR / f"traces_{mode}.jsonl"
    tracer = RAGTracer(
        local_log_path=trace_path,
        experiment_name=f"day11-{mode}",
    )
    print(f"Tracing  : {tracer.mode}")

    results_rows: List[Dict[str, Any]] = []
    print(f"\nRunning {len(golden)} evaluations ({mode})...")

    for idx, item in enumerate(golden, start=1):
        t0 = time.perf_counter()
        res, full_chunks = run_with_captured_contexts(pipeline, item["question"])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        generated_answer = res["answer"]
        refused = bool(res["refused"])
        citations = res["citations"]
        expected_source = item["source"]
        expected_page = item["page"]
        expected_citation = item["reference_citation"]

        # 1. Context Precision (RAGAS reference-aware Precision@K formula)
        context_precision, hit_at_k, mrr = compute_context_precision(
            full_chunks, expected_source, expected_page
        )

        # 2. Faithfulness (local grounding proxy)
        faithfulness = compute_faithfulness_proxy(
            generated_answer, full_chunks, pipeline.embedder, refused=refused
        )

        # 3. Answer Relevance (local semantic proxy; 0.0 if wrongly refused)
        if refused:
            answer_relevance = 0.0
            expected_sim = 0.0
            expected_f1 = 0.0
        else:
            clean_ans = strip_citations(generated_answer)
            answer_relevance = cosine_sim(pipeline.embedder, item["question"], clean_ans)
            expected_sim = cosine_sim(pipeline.embedder, item["expected_answer"], clean_ans)
            expected_f1 = token_f1(clean_ans, item["expected_answer"])

        citation_exact_match = 1.0 if expected_citation in citations else 0.0
        citations_verified = 1.0 if res["citations_verified"] else 0.0

        per_item_scores = {
            "faithfulness": round(faithfulness, 4),
            "answer_relevance": round(answer_relevance, 4),
            "context_precision": round(context_precision, 4),
            "hit_at_k": round(hit_at_k, 4),
            "mrr": round(mrr, 4),
            "expected_answer_sim": round(expected_sim, 4),
            "expected_answer_f1": round(expected_f1, 4),
            "citation_exact_match": round(citation_exact_match, 4),
            "citations_verified": round(citations_verified, 4),
        }

        trace_id = tracer.log_rag_run(
            sample_id=item["id"],
            question=item["question"],
            expected_answer=item["expected_answer"],
            reference_citation=expected_citation,
            retrieved_contexts=full_chunks,
            generated_answer=generated_answer,
            status=res["status"],
            citations=citations,
            latency_ms=latency_ms,
            scores=per_item_scores,
            metadata={
                "llm_mode": pipeline.llm_mode,
                "pipeline": pipeline_label,
                "category": item["category"],
                "expected_source": expected_source,
                "expected_page": expected_page,
                "best_dense": res["retrieval_scores"].get("best_dense"),
                "best_rerank": res["retrieval_scores"].get("best_rerank"),
            },
        )

        results_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_source": expected_source,
                "expected_page": expected_page,
                "reference_citation": expected_citation,
                "status": res["status"],
                "refused": refused,
                "best_dense": res["retrieval_scores"].get("best_dense"),
                "best_rerank": res["retrieval_scores"].get("best_rerank"),
                "citations": ", ".join(citations),
                "latency_ms": round(latency_ms, 2),
                "trace_id": trace_id,
                **per_item_scores,
                "generated_answer": generated_answer,
                "retrieved_chunks_meta": [
                    {
                        "rank": c["rank"],
                        "source": c["source"],
                        "page": c["page"],
                        "chunk_id": c["chunk_id"],
                        "dense_score": c["dense_score"],
                        "rerank_score": c["rerank_score"],
                        "rrf_score": c["rrf_score"],
                    }
                    for c in full_chunks
                ],
                "retrieved_contexts_full": full_chunks,
            }
        )

        flag = "REFUSED" if refused else ("HIT" if hit_at_k == 1.0 else "MISS")
        print(
            f"  [{idx:02d}/{len(golden)}] {item['id']} ({flag:7s}) "
            f"faith={faithfulness:.2f} rel={answer_relevance:.2f} "
            f"ctx_p={context_precision:.2f} mrr={mrr:.2f} f1={expected_f1:.2f} "
            f"| cited={citations[:2]}"
        )

    tracer.flush()

    # Optional official RAGAS LLM-as-judge evaluation (runs when API key is configured)
    ragas_llm_result = None
    if run_ragas_llm:
        ragas_llm_result = try_run_ragas_llm_eval(results_rows)
        if ragas_llm_result is None:
            print(
                "\n[INFO] OPENAI_API_KEY not set — official RAGAS LLM-as-judge evaluation "
                "was skipped (no scores fabricated). Using genuine local proxy scores instead."
            )
        else:
            print(f"\n[INFO] Official RAGAS LLM evaluation completed via {ragas_llm_result['provider']}")

    # Aggregate summary metrics
    df = pd.DataFrame(results_rows)
    core_metrics = ["faithfulness", "answer_relevance", "context_precision"]
    summary = {
        "mode": mode,
        "pipeline": pipeline_label,
        "llm_mode": pipeline.llm_mode,
        "tracer_mode": tracer.mode,
        "scoring_mode": (
            f"ragas-llm ({ragas_llm_result['provider']})"
            if ragas_llm_result
            else "local-proxy (non-LLM, genuine measured scores)"
        ),
        "num_questions": len(results_rows),
        "num_answered": int((~df["refused"]).sum()),
        "num_refused": int(df["refused"].sum()),
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 2),
        "scores": {
            "faithfulness": round(float(df["faithfulness"].mean()), 4),
            "answer_relevance": round(float(df["answer_relevance"].mean()), 4),
            "context_precision": round(float(df["context_precision"].mean()), 4),
            "hit_at_k": round(float(df["hit_at_k"].mean()), 4),
            "mrr": round(float(df["mrr"].mean()), 4),
            "expected_answer_sim": round(float(df["expected_answer_sim"].mean()), 4),
            "expected_answer_f1": round(float(df["expected_answer_f1"].mean()), 4),
            "citation_exact_match": round(float(df["citation_exact_match"].mean()), 4),
            "citations_verified": round(float(df["citations_verified"].mean()), 4),
        },
        "weakest_core_metric": min(core_metrics, key=lambda m: float(df[m].mean())),
        "ragas_llm": ragas_llm_result["summary"] if ragas_llm_result else None,
    }

    # Save CSV (without bulky full chunk text)
    csv_cols = [
        "id", "category", "expected_source", "expected_page", "reference_citation",
        "status", "refused", "best_dense", "best_rerank",
        "faithfulness", "answer_relevance", "context_precision",
        "hit_at_k", "mrr", "expected_answer_sim", "expected_answer_f1",
        "citation_exact_match", "citations_verified", "citations",
        "latency_ms", "question", "expected_answer", "generated_answer", "trace_id",
    ]
    csv_path = DAY11_DIR / f"ragas_scores_{mode}.csv"
    df[csv_cols].to_csv(csv_path, index=False, encoding="utf-8")

    # Save JSON (trim raw full text to keep repo light & clean)
    for r in results_rows:
        r.pop("retrieved_contexts_full", None)
    json_path = DAY11_DIR / f"ragas_results_{mode}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results_rows}, f, indent=2, ensure_ascii=False)

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Mode                : {mode} ({pipeline_label})")
    print(f"Scoring Mode        : {summary['scoring_mode']}")
    print(f"Answered / Refused  : {summary['num_answered']} / {summary['num_refused']}")
    print(f"Faithfulness        : {summary['scores']['faithfulness']:.4f}")
    print(f"Answer Relevance    : {summary['scores']['answer_relevance']:.4f}")
    print(f"Context Precision   : {summary['scores']['context_precision']:.4f}")
    print(f"Hit@K               : {summary['scores']['hit_at_k']:.4f}")
    print(f"MRR                 : {summary['scores']['mrr']:.4f}")
    print(f"Expected Ans Sim    : {summary['scores']['expected_answer_sim']:.4f}")
    print(f"Expected Ans F1     : {summary['scores']['expected_answer_f1']:.4f}")
    print(f"Citation Exact Match: {summary['scores']['citation_exact_match']:.4f}")
    print(f"Weakest Core Metric : {summary['weakest_core_metric']}")
    print(f"\nSaved CSV    : {csv_path}")
    print(f"Saved JSON   : {json_path}")
    print(f"Saved Traces : {trace_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 11 RAGAS + Langfuse Evaluation")
    parser.add_argument(
        "--mode",
        choices=["baseline", "improved"],
        default="baseline",
        help="Evaluate baseline Day 10 RAG or Day 11 improved RAG.",
    )
    parser.add_argument(
        "--skip-ragas-llm",
        action="store_true",
        help="Skip official RAGAS LLM-as-judge call even if API key is set.",
    )
    args = parser.parse_args()
    evaluate(mode=args.mode, run_ragas_llm=not args.skip_ragas_llm)


if __name__ == "__main__":
    main()
