
import json
import csv
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3

def load_json(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)

def retrieve(question, chunks, model):
    texts = [chunk["text"] for chunk in chunks]

    chunk_embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    scores = np.dot(chunk_embeddings, question_embedding)

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for index in top_indices:
        results.append({
            "source": chunks[index]["source"],
            "page": chunks[index]["page"],
            "chunk_id": chunks[index]["chunk_id"],
            "score": float(scores[index]),
            "text": chunks[index]["text"]
        })

    return results

def main():
    model = SentenceTransformer(MODEL_NAME)

    questions = load_json("questions.json")

    strategies = {
        "Fixed-Size": load_json("fixed_chunks.json"),
        "Heading-Based": load_json("heading_chunks.json")
    }

    output = []

    for question in questions:
        print(f"\nQuestion: {question}")

        for strategy, chunks in strategies.items():
            results = retrieve(question, chunks, model)

            best = results[0]

            print(f"\nStrategy: {strategy}")
            print(f"Best similarity: {best['score']:.4f}")
            print(f"Source: {best['source']}, Page: {best['page']}")
            print(f"Retrieved text: {best['text'][:300]}")

            output.append({
                "question": question,
                "strategy": strategy,
                "top_similarity": round(best["score"], 4),
                "source": best["source"],
                "page": best["page"],
                "chunk_id": best["chunk_id"],
                "retrieved_text": best["text"]
            })

    with open("retrieval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)

    print("\nRetrieval testing completed!")
    print("Results saved to retrieval_results.csv")

if __name__ == "__main__":
    main()
