from sentence_transformers import CrossEncoder
from hybrid_search import hybrid_search

# Load Cross-Encoder model
print("Loading Cross-Encoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Reranker ready!")

# Get query
query = input("\nEnter your query: ")

# Retrieve top 20 using Hybrid Search
print("\nRunning Hybrid Search...")

results = hybrid_search(query, top_k=20)

print("Retrieved", len(results), "chunks")

# Prepare query and document pairs
pairs = [
    [query, result["text"]]
    for result in results
]

# Rerank results
print("\nReranking results...")

scores = reranker.predict(pairs)

# Sort by Cross-Encoder scores
ranked_results = sorted(
    zip(results, scores),
    key=lambda x: x[1],
    reverse=True
)

# Display top 5
print("\nHybrid + Cross-Encoder Results:\n")

for rank, (result, score) in enumerate(
    ranked_results[:5], start=1
):

    print("Rank:", rank)
    print("Rerank Score:", round(float(score), 4))
    print("Source:", result["source"])
    print("Page:", result["page"])
    print("Chunk ID:", result["chunk_id"])
    print("Text:", result["text"][:500])
    print("-" * 60)