# Experiment log

Each entry: what changed, the numbers before and after, and the decision.

**Entries 1 and later are the current benchmark** (`benchmark/`): 9 documents of
8 types and 87 labelled questions, measured with `python benchmark/run.py`.
A question counts as found only if the retrieved chunk contains the evidence
quote (stricter than "right page"). **Entries marked "manuals"** are older:
they used 28 questions about two 3D-printer manuals and a page-level check.

> With 69 answerable questions, one question is about 1.5 percentage points.
> Differences of one or two questions are within noise.

---

## B1. New benchmark and vector-search baseline (2026-12-06)

Documents: a printer manual, the NIST Cybersecurity Framework, India's Model
Tenancy Act, a city employee handbook, a Python textbook chapter, the Ragas
paper (two columns), IRS tax tables, and a job description and resume written
for the benchmark. All 9 are searched together, like a user's library.

| | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| vector search (baseline) | 48% | 84% | 94% | 0.67 |

Weakest: the NIST guideline (hit@1 12%: many near-identical framework
paragraphs) and the Python chapter (25%: exercises crowd out definitions).

## B2. Hybrid search with Reciprocal Rank Fusion: worse (2026-12-06)

BM25 keyword search (own implementation) + vector search, fused with RRF.

| keyword depth / weight | hit@1 | hit@3 | hit@5 | MRR |
|---|---:|---:|---:|---:|
| 20 / 1.0 | 48% | 77% | 84% | 0.64 |
| 10 / 0.5 | 48% | 78% | 84% | 0.66 |
| 5 / 0.5 | 49% | 75% | 88% | 0.66 |
| 3 / 0.5 | 45% | 71% | 96% | 0.62 |

**Why:** manual questions dropped from 100% to 38% hit@5. "Filament", "nozzle"
and "MINI+" are rare in the library but on almost every manual page, so BM25
was unsure (top scores 9-11, all close), yet RRF gave its weak matches a full
vote: a chunk found by both lists at mediocre ranks beat the chunk vector
search had ranked first. **Decision:** don't ship RRF.

## B3. Score fusion: keyword search as a confidence-weighted nudge (2026-12-06)

final = cosine + boost * (BM25 / best BM25 for this question), keyword top 5.
When BM25 is unsure, every candidate gets about the same nudge; a clear
keyword winner moves up.

| boost | hit@1 | hit@3 | hit@5 | MRR |
|---:|---:|---:|---:|---:|
| 0.03 | 49% | 83% | 96% | 0.67 |
| 0.05 | 46% | 81% | 91% | 0.66 |
| 0.10 | 52% | 75% | 83% | 0.67 |

## B4. Contextual retrieval, keyword half (2026-12-06)

One model call per document writes a one-sentence description ("an employee
handbook from the City of Sacramento covering..."), added to every chunk for
keyword search. Per-chunk descriptions (Anthropic's original method) would need
one call per chunk: ~750 calls, far beyond the free tier's ~40 a day.

| boost 0.03 | hit@1 | hit@3 | hit@5 | MRR |
|---|---:|---:|---:|---:|
| vector only | 48% | 84% | 94% | 0.67 |
| + keyword boost | 49% | 83% | 96% | 0.67 |
| **+ document description** | **51%** | 83% | **96%** | **0.68** |

**By question style** (vector → hybrid + description):

| style | questions | hit@1 | hit@5 | MRR |
|---|---:|---:|---:|---:|
| direct (uses the document's words) | 25 | 56% → **68%** | 96% → 96% | 0.72 → **0.81** |
| exact (codes, names, numbers) | 18 | 44% → 44% | 94% → **100%** | 0.65 → 0.66 |
| paraphrase (different words) | 26 | 42% → 38% | 92% → 92% | 0.64 → 0.58 |

**Findings:** keywords help exactly where theory says: shared wording and
exact terms. They can't help paraphrases and add a little noise there. Overall
gains are small (about 2 questions), so they are within noise on this set.
**Decision:** ship hybrid + descriptions (boost 0.03) as the default, keep
`RETRIEVAL=vector` as a setting, and report the per-style numbers rather than
claiming a big overall win. The boost was picked on this same set, so a fresh
question set would be the honest next check.

**Next:** the embedding half (description inside the embedded text) needs all
~750 chunks re-embedded; the free tier's daily embedding limit stopped it at
134. Run `python benchmark/run.py --method contextual` after the quota resets.

## B5. Refusal threshold on the new benchmark (2026-12-06)

| MIN_SCORE | answerable passed | unanswerable refused before the model |
|---:|---:|---:|
| 0.500 | 100% | 6% |
| **0.550** | **100%** | **50%** |
| 0.600 | 93% | 56% |
| 0.631 | 90% | 56% |
| 0.650 | 83% | 67% |

0.631 (tuned on the manuals) would refuse 10% of real questions on other
documents. **Decision:** default `MIN_SCORE` is now 0.55: no answerable
question is refused, half of the unanswerable ones are stopped without a model
call, and the grounded prompt handles the rest.

---

# Earlier experiments (manuals)


## 1. Chunk size and overlap sweep (2026-10-16)

Embedding model `gemini-embedding-001`, Chroma with cosine distance.

| chunk size | overlap | chunks | hit@1 | hit@3 | hit@5 | hit@12 | MRR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0 | 358 | 79% | 89% | 100% | 100% | 0.87 |
| **100** | **20** | **409** | **86%** | **93%** | **100%** | **100%** | **0.91** |
| 100 | 50 | 557 | 82% | 93% | 93% | 100% | 0.88 |
| 200 | 40 | 219 | 86% | 93% | 100% | 100% | 0.90 |
| 300 | 60 | 159 | 79% | 96% | 100% | 100% | 0.87 |

**Findings**

- **Overlap 0 -> 20 helped:** hit@1 79% -> 86%, MRR 0.87 -> 0.91. Three
  questions moved up to rank 1 (PLA temperatures, MBL failing, XL fuse) and one
  moved down (XL factory reset). Facts split across a chunk border appear
  whole in one chunk once neighbours overlap.
- **Overlap 50 did not help:** hit@5 dropped to 93%. With 557 heavily
  overlapping chunks, near-duplicates of the same wrong page fill several
  top-5 slots and push the right page out.
- **Chunk size 200/40 ties 100/20** (MRR 0.90 vs 0.91) with about half the
  chunks, so it's a valid cheaper option. 300/60 is weaker at rank 1.
- **Main failure pattern is product confusion.** For "Nothing comes out of
  my MINI's nozzle", the XL's almost identical nozzle-cleaning page (XL p53)
  ranked first, and the right MINI page came 4th. The manuals share a lot of
  wording.

**Decision:** keep 100 words / 20 overlap (already the default).

**Ideas to test later**
- Filter by product when the question names one (Chroma `where={"source": ...}`).
- Put the product name in front of each chunk before embedding.

---

## 2. TOP_K 12 -> 5 (2026-10-16)

| | TOP_K | chunks sent to Gemini | words of context (approx.) | right page included (eval set) |
|---|---:|---:|---:|---:|
| Before | 12 | 12 | ~1,200 | 100% (hit@12) |
| After | 5 | 5 | ~500 | 100% (hit@5) |

**Why:** the right page was always in the top 5, so chunks 6-12 only added
length and distractors (often the other printer's pages).

**Risk:** for "How do I take the filament out of my MINI+?" the right page
sits exactly at rank 5, so there's no margin. Watch it in the Phase 5 traces.
(Entry 4 shows what really happened.)

---

## 3. "I don't know" threshold (2026-10-16)

`python choose_threshold.py` takes the best retrieval score of every eval
question (28 answerable, 8 not covered by the manuals) for the 100/20 setting.

| | best score |
|---|---:|
| Lowest answerable question (XL factory reset) | 0.645 |
| Highest not-covered question **below** that (Tesla warranty) | 0.617 |
| Not-covered questions **above** every cutoff: resin 0.733, XL price 0.726, refund 0.667 | - |
| Fully off-topic (cat food, sourdough, World Cup) | 0.48-0.52 |

| threshold | answerable answered | not-covered refused before the model |
|---:|---:|---:|
| none | 100% | 0% |
| **0.631 (chosen)** | **100%** | **62% (5 of 8)** |
| 0.673 (best balanced accuracy) | 93% | 75% |

**Decision:** `MIN_SCORE = 0.631`, the highest cutoff that still answers every
real question. 0.673 would refuse one more off-topic question but also two
real customer questions. For a support bot, refusing a real question is the
worse mistake.

**Key finding:** near-miss questions (they sound like the product, but the
answer isn't in the manual) can score **higher** than real questions, so no
score cutoff can catch them. They're handled by the second layer, the prompt
rule "answer only from the context, otherwise say you don't have enough
information".

**Caveat:** the safety margin is small (0.645 vs 0.617), and there are only 8
not-covered questions. More real traffic would be needed to tune it well.

---

## 4. End-to-end check of both refusal layers (2026-10-16)

Real run of `rag_assistant.py` (TOP_K 5, MIN_SCORE 0.631):

| Question | Best score | Layer that handled it | Result |
|---|---:|---|---|
| What should I feed a cat? | 0.519 | 1. threshold | refused, model **not called** |
| Can the Prusa XL print with resin? | 0.733 | 2. prompt | model refused ("not enough information") |
| How much does the Prusa XL cost in the US? | 0.726 | 2. prompt | model refused |
| How do I return my printer and get a refund? | 0.667 | 2. prompt | model refused |
| How do I take the filament out of my MINI+? | 0.749 | - | partial: no invented steps, but it missed the real answer |

No hallucinated answers in this run.

**Limitation found: page-level evaluation is too generous.** For the MINI
unloading question, `evaluate.py` counted a hit because a chunk from page 19
ranked 5th. But that chunk (c1) is about *loading*. The chunk with the
*unloading* steps (c4) isn't even in the top 12. It mixes two topics
(unloading + "First Layer Calibration"), and the customer's words ("take the
filament out") don't match the manual's ("Unload filament"). The model
correctly said it didn't have the MINI steps, so the answer was safe but not
useful.

**Next steps**
- Score at chunk level (does the retrieved text contain the answer?), or
  judge the final answers, not just the page.
- Chunk by headings, so a section like "Unloading filament" stays in one chunk.
- Hybrid search (keyword + vector), so exact terms like "unload" count more.
- Filter by product when the question names one (fixes the MINI/XL mix-ups).
