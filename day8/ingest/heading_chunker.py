
import json
import re

def split_by_headings(text):
    # Detect common document heading formats
    heading_pattern = re.compile(
        r"(?m)^(?:"
        r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,100}|"
        r"[A-Z][A-Z\s]{3,80}"
        r")$"
    )

    matches = list(heading_pattern.finditer(text))
    chunks = []

    if not matches:
        return [text.strip()] if text.strip() else []

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

    return chunks

def chunk_documents():
    with open("parsed.json", "r", encoding="utf-8") as f:
        documents = json.load(f)

    heading_chunks = []

    for doc in documents:
        chunks = split_by_headings(doc["text"])

        for i, chunk in enumerate(chunks):
            heading_chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": i,
                "text": chunk
            })

    with open("heading_chunks.json", "w", encoding="utf-8") as f:
        json.dump(heading_chunks, f, indent=2, ensure_ascii=False)

    print(f"Created {len(heading_chunks)} heading-based chunks!")
    print("Saved to heading_chunks.json")

if __name__ == "__main__":
    chunk_documents()
