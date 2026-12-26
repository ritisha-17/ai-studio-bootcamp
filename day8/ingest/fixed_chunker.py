
import json
from pathlib import Path

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def fixed_chunk(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE

        chunks.append(text[start:end])

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

def chunk_documents():
    with open("parsed.json", "r", encoding="utf-8") as f:
        documents = json.load(f)

    chunked_data = []

    for doc in documents:
        chunks = fixed_chunk(doc["text"])

        for i, chunk in enumerate(chunks):
            chunked_data.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": i,
                "text": chunk
            })

    with open("fixed_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunked_data, f, indent=2, ensure_ascii=False)

    print(f"Created {len(chunked_data)} chunks!")
    print("Saved to fixed_chunks.json")

if __name__ == "__main__":
    chunk_documents()
