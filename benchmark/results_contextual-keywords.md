# Benchmark results: hybrid + document description in keyword search

Run: 2026-12-06 16:01 | chunks 100 words, 20 overlap | top 5 | gemini-embedding-001

## Retrieval (evidence chunk found, searching all 9 documents)

| document type | questions | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| career | 16 | 75% | 88% | 94% | 0.82 |
| guideline | 8 | 12% | 75% | 100% | 0.48 |
| law | 8 | 50% | 88% | 100% | 0.68 |
| manual | 8 | 38% | 75% | 100% | 0.57 |
| paper | 7 | 57% | 71% | 86% | 0.67 |
| policy | 8 | 50% | 100% | 100% | 0.75 |
| study | 8 | 50% | 75% | 88% | 0.66 |
| tables | 6 | 50% | 83% | 100% | 0.70 |
| **ALL** | 69 | 51% | 83% | 96% | 0.68 |

## Retrieval by question style

| style | questions | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| direct | 25 | 68% | 92% | 96% | 0.81 |
| exact | 18 | 44% | 83% | 100% | 0.66 |
| paraphrase | 26 | 38% | 73% | 92% | 0.58 |

## Refusal threshold (best-match score)

| MIN_SCORE | answerable passed | unanswerable refused |
|---:|---:|---:|
| 0.500 | 100% | 6% |
| 0.550 | 100% | 50% |
| 0.600 | 93% | 56% |
| 0.631 | 90% | 56% |
| 0.650 | 83% | 67% |
| 0.700 | 52% | 89% |

## Not in the top 5

- [study/direct] What is a function in Python? -> rank >10; top hit: study_python_functions.pdf p16
- [paper/paraphrase] Does Ragas need human-written reference answers to score a system? -> rank >10; top hit: paper_ragas.pdf p1
- [career/paraphrase] What stops a worse model from going live? -> rank >10; top hit: paper_ragas.pdf p2
