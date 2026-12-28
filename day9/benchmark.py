import json
from sentence_transformers import CrossEncoder
from hybrid_search import hybrid_search, model, embeddings, chunks


def get_unique_results(results, top_k=5):
    unique_results = []
    seen = set()

    for result in results:
        key = (result["source"], result["chunk_id"])

        if key not in seen:
            seen.add(key)
            unique_results.append(
                f'{result["source"]}#{result["chunk_id"]}'
            )

        if len(unique_results) >= top_k:
            break

    return unique_results


with open("queries.json", "r", encoding="utf-8") as f:
    queries = json.load(f)

print("Total queries:", len(queries))

print("Loading Cross-Encoder...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

benchmark_results = []

for i, query in enumerate(queries, start=1):

    print(f"\nProcessing Query {i}: {query}")

    # Dense Search
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    dense_scores = embeddings @ query_embedding

    dense_indices = dense_scores.argsort()[::-1]

    dense_results = get_unique_results(
        [chunks[idx] for idx in dense_indices],
        top_k=5
    )

    # Hybrid Search
    hybrid_results = hybrid_search(query, top_k=20)

    hybrid_ids = get_unique_results(
        hybrid_results,
        top_k=5
    )

    # Hybrid + Cross-Encoder Reranking
    top20 = hybrid_search(query, top_k=20)

    pairs = [
        [query, result["text"]]
        for result in top20
    ]

    rerank_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(top20, rerank_scores),
        key=lambda x: x[1],
        reverse=True
    )

    reranked_results = get_unique_results(
        [result for result, score in reranked],
        top_k=5
    )

    benchmark_results.append({
        "query": query,
        "dense_top5": dense_results,
        "hybrid_top5": hybrid_ids,
        "hybrid_rerank_top5": reranked_results
    })

    print("Dense:", dense_results)
    print("Hybrid:", hybrid_ids)
    print("Hybrid + Rerank:", reranked_results)


with open("benchmark_results.json", "w", encoding="utf-8") as f:
    json.dump(
        benchmark_results,
        f,
        ensure_ascii=False,
        indent=4
    )


with open("benchmark.md", "w", encoding="utf-8") as f:

    f.write("# Day 9 Retrieval Benchmark\n\n")

    f.write(
        "Comparison of Dense Search, Hybrid Search "
        "and Hybrid + Cross-Encoder Reranking.\n\n"
    )

    f.write("| Query | Dense Top-5 | Hybrid Top-5 | Hybrid + Rerank Top-5 |\n")
    f.write("|---|---|---|---|\n")

    for result in benchmark_results:

        f.write(
            f"| {result['query']} "
            f"| {', '.join(result['dense_top5'])} "
            f"| {', '.join(result['hybrid_top5'])} "
            f"| {', '.join(result['hybrid_rerank_top5'])} |\n"
        )


print("\nBenchmark completed!")
print("Saved benchmark_results.json")
print("Saved benchmark.md")