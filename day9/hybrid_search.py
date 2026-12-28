import json
import re
import numpy as np
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Load Day 8 chunks
file_path = Path("../day8/fixed_chunks.json")

with open(file_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("Total chunks:", len(chunks))

# Tokenization for BM25
def tokenize(text):
    return re.findall(r"\b[\w-]+\b", text.lower())

# BM25 Search
corpus = [tokenize(chunk["text"]) for chunk in chunks]
bm25 = BM25Okapi(corpus)

# Load multilingual embedding model
print("Loading multilingual model...")

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Generate dense embeddings
print("Generating chunk embeddings...")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embeddings ready!")

# Hybrid Search
def hybrid_search(query, top_k=5):

    # BM25 ranking
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranking = np.argsort(bm25_scores)[::-1]

    # Dense Search ranking
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    dense_scores = embeddings @ query_embedding

    dense_ranking = np.argsort(dense_scores)[::-1]

    # Reciprocal Rank Fusion
    rrf_scores = np.zeros(len(chunks))

    k = 60

    for rank, idx in enumerate(bm25_ranking):
        rrf_scores[idx] += 1 / (k + rank + 1)

    for rank, idx in enumerate(dense_ranking):
        rrf_scores[idx] += 1 / (k + rank + 1)

    # Get top results
    top_indices = np.argsort(rrf_scores)[::-1][:top_k]

    return [
        {
            "rank": rank,
            "score": float(rrf_scores[idx]),
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "chunk_id": chunks[idx]["chunk_id"],
            "text": chunks[idx]["text"]
        }
        for rank, idx in enumerate(top_indices, start=1)
    ]

# Test query
if __name__ == "__main__":

    query = input("\nEnter your query: ")

    results = hybrid_search(query)

    print("\nHybrid Search Results:\n")

    for result in results:

        print("Rank:", result["rank"])
        print("RRF Score:", round(result["score"], 5))
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Chunk ID:", result["chunk_id"])
        print("Text:", result["text"][:500])
        print("-" * 60)