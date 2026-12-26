
import json
from pathlib import Path

def load_chunks(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)

def calculate_stats(chunks):
    total_chunks = len(chunks)

    if total_chunks == 0:
        return 0, 0

    total_characters = sum(len(chunk["text"]) for chunk in chunks)
    average_size = total_characters / total_chunks

    return total_chunks, round(average_size, 2)

def compare():
    fixed_chunks = load_chunks("fixed_chunks.json")
    heading_chunks = load_chunks("heading_chunks.json")

    fixed_count, fixed_avg = calculate_stats(fixed_chunks)
    heading_count, heading_avg = calculate_stats(heading_chunks)

    results = {
        "Fixed-Size Chunking": {
            "Total Chunks": fixed_count,
            "Average Chunk Size (characters)": fixed_avg
        },
        "Heading-Based Chunking": {
            "Total Chunks": heading_count,
            "Average Chunk Size (characters)": heading_avg
        }
    }

    print("\nCHUNKING STRATEGY COMPARISON")
    print("-" * 50)

    for strategy, stats in results.items():
        print(f"\n{strategy}")
        for key, value in stats.items():
            print(f"{key}: {value}")

    with open("chunk_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nComparison saved to chunk_comparison.json")

if __name__ == "__main__":
    compare()
