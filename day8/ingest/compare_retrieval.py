import csv
from collections import defaultdict

input_file = "retrieval_evaluation.csv"
output_file = "retrieval_comparison.csv"

scores = defaultdict(list)

with open(input_file, "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        value = row["relevant"].strip()

        if value in ("0", "1"):
            scores[row["strategy"]].append(int(value))

comparison = []

print("\nRETRIEVAL STRATEGY COMPARISON")

for strategy in ["Fixed-Size", "Heading-Based"]:
    values = scores[strategy]

    total = len(values)
    relevant = sum(values)
    accuracy = (relevant / total) * 100 if total else 0

    print(f"\nStrategy: {strategy}")
    print(f"Total Questions: {total}")
    print(f"Relevant Results: {relevant}")
    print(f"Accuracy: {accuracy:.2f}%")

    comparison.append({
        "strategy": strategy,
        "total_questions": total,
        "relevant_results": relevant,
        "accuracy": f"{accuracy:.2f}%"
    })

with open(output_file, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=comparison[0].keys())
    writer.writeheader()
    writer.writerows(comparison)

print("\nComparison saved to retrieval_comparison.csv")