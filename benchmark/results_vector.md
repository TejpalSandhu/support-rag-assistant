# Benchmark results: baseline: vector search

Run: 2026-12-06 16:00 | chunks 100 words, 20 overlap | top 5 | gemini-embedding-001

## Retrieval (evidence chunk found, searching all 9 documents)

| document type | questions | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| career | 16 | 75% | 88% | 88% | 0.81 |
| guideline | 8 | 12% | 88% | 100% | 0.46 |
| law | 8 | 62% | 100% | 100% | 0.81 |
| manual | 8 | 38% | 75% | 100% | 0.58 |
| paper | 7 | 43% | 57% | 86% | 0.58 |
| policy | 8 | 50% | 100% | 100% | 0.75 |
| study | 8 | 25% | 62% | 88% | 0.50 |
| tables | 6 | 50% | 100% | 100% | 0.72 |
| **ALL** | 69 | 48% | 84% | 94% | 0.67 |

## Retrieval by question style

| style | questions | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| direct | 25 | 56% | 84% | 96% | 0.72 |
| exact | 18 | 44% | 89% | 94% | 0.65 |
| paraphrase | 26 | 42% | 81% | 92% | 0.64 |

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

- [study/direct] What is a function in Python? -> rank >10; top hit: study_python_functions.pdf p26
- [paper/paraphrase] Does Ragas need human-written reference answers to score a system? -> rank 10; top hit: paper_ragas.pdf p1
- [career/paraphrase] What stops a worse model from going live? -> rank >10; top hit: paper_ragas.pdf p2
- [career/exact] Who is the hiring manager? -> rank 9; top hit: policy_sacramento_handbook.pdf p6
