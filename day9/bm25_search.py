import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

# Load Day 8 chunks
file_path = Path("../day8/fixed_chunks.json")

with open(file_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Tokenize text
def tokenize(text):
    return re.findall(r"\b[\w-]+\b", text.lower())

# Prepare corpus
corpus = [tokenize(chunk["text"]) for chunk in chunks]

# Create BM25 model
bm25 = BM25Okapi(corpus)

print("BM25 Search Ready!")
print("Total chunks:", len(chunks))

# Search
query = input("\nEnter your query: ")
query_tokens = tokenize(query)

scores = bm25.get_scores(query_tokens)

# Get top 5 results
top_indices = scores.argsort()[::-1][:5]

print("\nTop 5 Results:\n")

for rank, idx in enumerate(top_indices, start=1):
    chunk = chunks[idx]

    print(f"Rank: {rank}")
    print(f"Score: {scores[idx]:.4f}")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page']}")
    print(f"Chunk ID: {chunk['chunk_id']}")
    print(f"Text: {chunk['text'][:500]}")
    print("-" * 60)