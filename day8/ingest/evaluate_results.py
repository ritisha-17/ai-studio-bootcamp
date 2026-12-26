
import csv

INPUT_FILE = "retrieval_results.csv"
OUTPUT_FILE = "retrieval_evaluation.csv"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    results = list(csv.DictReader(f))

for row in results:
    row["relevant"] = ""

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Created evaluation file with {len(results)} results!")
print(f"Saved to {OUTPUT_FILE}")
print("Mark relevant as 1 if the text answers the question, otherwise 0.")
