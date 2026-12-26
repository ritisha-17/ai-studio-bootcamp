# Day 8 - Ingestion Pipeline Comparison

## Objective
To ingest three policy/manual PDFs and compare Fixed-Size Chunking and Heading-Based Chunking using the same 10 questions.

## Chunking Comparison

| Strategy | Total Chunks | Average Chunk Size |
|---|---:|---:|
| Fixed-Size | 531 | 910.54 characters |
| Heading-Based | 779 | 487.82 characters |

## Retrieval Evaluation

| Strategy | Questions Evaluated | Relevant Results | Hit Rate |
|---|---:|---:|---:|
| Fixed-Size | 10 | 5 | 50% |
| Heading-Based | 10 | 5 | 50% |

## Conclusion
Both chunking strategies achieved a retrieval hit rate of 50% across the same 10 questions.

Fixed-Size Chunking produced fewer, larger chunks, while Heading-Based Chunking produced more, smaller chunks.

Further improvements to chunking and retrieval methods may help improve retrieval accuracy.