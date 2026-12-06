# Support RAG Assistant

[![CI](https://github.com/TejpalSandhu/support-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/TejpalSandhu/support-rag-assistant/actions/workflows/ci.yml)

Chat with your own PDFs: manuals, policies, contracts, papers, study notes,
job descriptions. Users sign in with Google, upload documents and ask
questions; every answer cites the pages it came from, and questions the
documents don't cover are refused instead of guessed.

Built around the parts of RAG that matter in production:

- **Retrieval measured on a benchmark**: 9 documents of 8 types, 87 labelled questions, evidence-level scoring
- **Hybrid search and contextual retrieval**, kept only where the benchmark showed they help
- **Refusing what the documents don't cover**: a calibrated score threshold plus a grounded prompt
- **Observability**: every answer traced in Langfuse, with user feedback and a live metrics page
- **Multi-user and private**: Google sign-in, per-user documents, chats and daily limits
- **Shipped like a real service**: 105 automated tests, CI/CD with GitHub Actions, Docker, automatic deploys to Azure

## Results at a glance

On the [benchmark](#benchmark) (69 answerable + 18 unanswerable questions,
all 9 documents searched together):

| | vector search | + hybrid search & document context |
|---|---:|---:|
| Evidence chunk in the top 5 | 94% | **96%** |
| Evidence chunk ranked first | 48% | **51%** |
| MRR@10 | 0.67 | **0.68** |
| ... for questions using the document's own words (MRR) | 0.72 | **0.81** |
| ... for exact codes, names and numbers (top 5) | 94% | **100%** |
| Answerable questions refused by the threshold | 0% | 0% |
| Unanswerable questions stopped before calling the model | 50% | 50% |

Every change, including the ones that made things worse, is in
[experiments.md](experiments.md).

## Architecture

```mermaid
flowchart LR
    U[Browser<br/>React] -->|HTTPS + Google sign-in| A[Azure Container Apps<br/>FastAPI serving API + website<br/>scales to zero]
    A -->|embeddings, answers| G[Gemini API<br/>main + fallback model]
    A --> P[(Neon PostgreSQL<br/>chats, daily usage)]
    A --> B[(Azure Blob Storage<br/>index backups)]
    A -.->|traces, feedback| L[Langfuse<br/>metrics API]
    H[GitHub Actions] -->|tests pass: build image,<br/>push to GHCR, deploy via OIDC| A
```

**How a document is indexed and a question answered:**

```mermaid
flowchart LR
    A[PDF] -->|pypdf, page by page| B[Chunks<br/>100 words, 20 overlap]
    A -->|one model call| X[Document description]
    X --> B
    B -->|description + chunk,<br/>Gemini embeddings| C[(Chroma)]
    Q[Question] --> D[Vector search<br/>+ BM25 keyword boost<br/>this user's chunks only]
    C --> D
    D --> E{Best similarity<br/>>= MIN_SCORE?}
    E -->|no| F[Not covered.<br/>Model not called]
    E -->|yes| G[Gemini answers from the<br/>top 5 chunks, with citations]
    D -.-> L[Langfuse trace]
    E -.-> L
    G -.-> L
```

1. **Ingest:** each PDF page is split into overlapping 100-word chunks; a chunk
   never spans two pages, so every answer can cite a page.
2. **Contextual retrieval:** one model call per document writes a one-sentence
   description ("an employee handbook from the City of Sacramento covering pay,
   leave and benefits"), stored with every chunk and added to its text for
   search. A chunk like "push it until the gears grab it" then also says which
   document it comes from. (Anthropic's original method writes one per chunk;
   that would be ~750 calls for the benchmark, beyond the free tier.)
3. **Embed and store:** chunks are embedded with `gemini-embedding-001` in
   batches into a persistent Chroma collection, only new or changed chunks.
4. **Hybrid search:** vector search finds chunks by meaning; BM25 keyword
   search (implemented in [rag_assistant.py](rag_assistant.py)) adds a small,
   confidence-weighted nudge, so an exact code, name or number can move a chunk
   up without letting weak keyword matches reorder everything.
5. **Two refusal layers:** if the best similarity is below `MIN_SCORE`, the
   assistant says the documents don't cover it and skips the model call;
   otherwise the prompt tells the model to answer only from the retrieved text.
6. **Answer, with a fallback:** if the main model is busy, over its free-tier
   limit or too slow, a second model is asked straight away.
7. **Trace:** every question becomes a Langfuse trace with the retrieved
   chunks, the relevance check, the prompt, the answer, the model that answered,
   token usage and timings.

## Benchmark

[benchmark/](benchmark/) measures retrieval on documents chosen to stress it
in different ways:

| type | document | what it tests |
|---|---|---|
| manual | Original Prusa MINI+ user manual | step-by-step text, the same words on every page |
| guideline | NIST Cybersecurity Framework 2.0 | formal terms, codes like `PR.AA` |
| law | Model Tenancy Act (India) | clause lookup |
| policy | City of Sacramento employee handbook | "what's the rule for X?" |
| study | OpenStax *Introduction to Python*, chapter 6 | definitions mixed with exercises |
| paper | Ragas (arXiv 2309.15217) | two columns, words hyphenated across lines |
| tables | IRS Publication 15-B, pages with tables | tables flattened into text |
| career | a job description and a resume written for the benchmark | short, fact-dense, exact names |

The repository stores only links, SHA-256 fingerprints and page ranges
([manifest.json](benchmark/manifest.json)); `build.py` downloads and checks the
files. Each of the 87 questions ([questions.json](benchmark/questions.json))
is direct, paraphrased, exact-term, a near miss or off-topic, and answerable
ones carry an **evidence quote**: a result counts only if the retrieved chunk
contains it. `run.py --check` verifies every quote against the real chunks
before any API call.

```bash
python benchmark/build.py                       # download and check the documents
python benchmark/run.py --check                 # verify the labels (no API calls)
python benchmark/run.py --method vector         # also: hybrid, contextual-keywords, contextual
```

**What it showed:**

- **Reciprocal Rank Fusion made things worse** (top-5 hit rate 94% → 84%).
  Words like "filament" are rare in the library but on every manual page, so
  BM25 was unsure, yet RRF gave its weak matches a full vote and pushed out
  chunks that vector search had ranked first. Score fusion with a small,
  confidence-weighted keyword boost fixed it.
- **Keywords help exactly where theory says.** Questions using the document's
  own words: MRR 0.72 → 0.81; exact codes and numbers: top-5 94% → 100%;
  paraphrased questions: slightly worse (0.64 → 0.58), since there are no
  shared words to match. Overall gains are about 2 questions out of 69, within
  noise, which is why the per-style numbers are reported.
- **A threshold tuned on one kind of document doesn't transfer.** 0.631, tuned
  earlier on the manuals, would refuse 10% of real questions here; 0.55 refuses
  none and still stops half of the unanswerable ones before the model is called.

Earlier experiments on the two printer manuals (chunk size and overlap, top-k
from 12 to 5, which cut the prompt by 58%) are at the end of
[experiments.md](experiments.md).

## The web app

### Sign-in and access

1. The website shows Google's sign-in button; Google gives the browser a
   signed ID token for the chosen account.
2. The backend verifies Google's signature, that the token was issued for this
   app, that the email is verified and that it's in `ALLOWED_EMAILS`.
3. It then sets a session cookie for 7 days: signed, HttpOnly and SameSite.
   The allowlist is checked on every request, so removing someone locks them
   out immediately. It exists so a public URL can't use up the free AI quota.

The live site runs with `REQUIRE_LOGIN=true`: if the Google settings are ever
missing, it refuses to start rather than run open to everyone.

### Each person's data stays theirs

- **Documents:** every chunk stores its owner, and listing, searching and
  deleting only ever see the signed-in person's chunks. Files and backups live
  under a short hash of the email, so addresses don't appear in paths.
- **Chats** are saved in PostgreSQL ([Neon](https://neon.com), free tier):

  ```
  chats        id | owner | title | created_at | updated_at
  messages     id | chat_id -> chats | role | content | details (sources, score, trace) | created_at
  daily_usage  owner | day | questions
  ```

  Every query filters by owner, so someone else's chat ID just returns "not
  found". A question and its answer are saved in one transaction, and the daily
  counter is a single `INSERT ... ON CONFLICT DO UPDATE`.
- **Daily limit:** each person gets `DAILY_QUESTION_LIMIT` questions a day
  (default 20); failed answers don't count.
- **Feedback** is only accepted on answers in your own chats.

### Feedback and metrics

Each answer has 👍/👎 buttons, saved as a Langfuse score on that answer's trace.
The **Metrics** page reads Langfuse's real-time Metrics API: questions asked,
answered, refused before calling the model, failed, average and p95 response
time, and the 👍 rate. The owner (the first email in `ALLOWED_EMAILS`) can
switch to **Everyone**, which adds a questions-per-person table.

## Tracing with Langfuse

```
support-question                 question in, final answer out; user + chat (session)
├── embed-question   (embedding)  model, time taken
├── retrieve         (retriever)  method, the 5 chunks with source, page and score
├── relevance-check  (guardrail)  best score vs MIN_SCORE -> covered or not
└── answer           (generation) full prompt, answer, model used, token usage
```

Traces carry the user's email and the chat ID (each chat is one Langfuse
session), and the live site tags them `production` so local experiments never
mix into the live metrics. Without keys, tracing is simply off.

## Deployment

Every push to `main` runs [.github/workflows/ci.yml](.github/workflows/ci.yml):

```
backend tests (pytest + a throwaway PostgreSQL) ─┐
website lint, tests, build (ESLint, Vitest)      ├─► Docker image builds ─► deploy to Azure
                                                 ┘   (only for main)
```

The deploy job builds one image (API plus the built website), pushes it to
GitHub Container Registry tagged with the commit ID, logs in to Azure with
OIDC (no stored password; the identity only trusts this repository's `main`
branch), points the container app at the new image and checks `/api/health`.

- **One container that scales to zero:** it only runs (and costs) while in use.
- **Storage:** Chroma lives on the container's disk, because its SQLite file is
  unreliable on network drives. Each indexed PDF's chunks and vectors are
  backed up as JSON to Azure Blob Storage, and a fresh container rebuilds the
  index from those backups without calling Gemini.
- **Secrets** are Azure secrets, copied from `.env` by `deploy/set-azure-secrets.ps1`.
- **Region:** Korea Central. The Gemini API rejects requests from Hong Kong (the
  first region tried), and the student subscription only offers "express"
  environments: one container per app and no mounted storage, which shaped the
  single-container and Blob-backup design.

## Run it locally

Requirements: Python 3.12, a free [Gemini API key](https://aistudio.google.com/apikey),
and [Node.js](https://nodejs.org) 20+ for the website.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env, then add your keys
```

Only `GEMINI_API_KEY` is required. Without `GOOGLE_CLIENT_ID` login is off,
without `DATABASE_URL` chats are kept in memory, and without Langfuse keys
tracing is off.

| Command | What it does |
|---|---|
| `uvicorn api:app --reload` | The web API; try it at http://127.0.0.1:8000/docs |
| `cd frontend && npm install && npm run dev` | The website at http://localhost:5173 |
| `docker compose up --build` | API + website in containers at http://localhost:8080 |
| `pytest` | Backend tests (fake Gemini and Google, no quota used) |
| `cd frontend && npm test && npm run lint` | Website tests and code checks |
| `python benchmark/run.py --method hybrid` | Retrieval benchmark (see [Benchmark](#benchmark)) |
| `python rag_assistant.py` | A terminal version over the PDFs in `pdfs/` |

To run the store tests against a real PostgreSQL as CI does:

```bash
docker run -d --rm -e POSTGRES_PASSWORD=postgres -p 5432:5432 postgres:18
set TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres   # macOS/Linux: export ...
pytest
```

## Configuration

All settings are environment variables (locally in `.env`; see [.env.example](.env.example)).

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini embeddings and answers (required) |
| `GENERATION_MODEL` / `FALLBACK_MODEL` | Answer model, and the one asked when it's busy (`none` turns the fallback off) |
| `RETRIEVAL` | `hybrid` (default) or `vector` |
| `CONTEXTUAL` | Add a document description to every chunk (default `true`; one model call per upload) |
| `KEYWORD_BOOST` / `KEYWORD_DEPTH` | How much a keyword match can add (default 0.03) and how many keyword matches count (5) |
| `MIN_SCORE` | Relevance threshold (default 0.55) |
| `GOOGLE_CLIENT_ID` | Turns on Google sign-in |
| `SESSION_SECRET` | Signs session cookies (32+ random characters) |
| `ALLOWED_EMAILS` | Who may sign in, comma-separated; the first is the owner |
| `DAILY_QUESTION_LIMIT` | Questions per person per day (default 20) |
| `DATABASE_URL` | PostgreSQL for chats and daily usage |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | Tracing, feedback and metrics |
| `LANGFUSE_TRACING_ENVIRONMENT` | Tags traces (`production` on the live site) |
| `AZURE_STORAGE_CONNECTION_STRING` | Back up the index to Blob Storage instead of a local folder |
| `CHROMA_PATH`, `DATA_DIR`, `STATIC_DIR` | Where the index, data and built website live |
| `COOKIE_SECURE`, `REQUIRE_LOGIN` | `true` on the live site |

## Web API

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Is the server up? (no login needed) |
| `GET /api/auth/config` | Google client ID for the sign-in button |
| `POST /api/auth/google` | Sign in with a Google ID token; sets the session cookie |
| `POST /api/auth/logout` | Sign out |
| `GET /api/me` | Who is signed in, owner or not, questions left today |
| `GET /api/documents` | Your PDFs with chunk counts and status |
| `POST /api/documents` | Upload a PDF; it's indexed in the background |
| `DELETE /api/documents/{name}` | Remove one of your PDFs and its chunks |
| `POST /api/ask` | `{"question": "...", "chat_id": "..."}` → answer, sources, score, trace link, chat ID |
| `GET /api/chats` | Your saved chats, newest first |
| `GET /api/chats/{id}` | One chat's questions and answers |
| `DELETE /api/chats/{id}` | Delete a chat |
| `POST /api/feedback` | `{"trace_id": "...", "helpful": true}`: 👍/👎 on one of your answers |
| `GET /api/metrics?days=7&scope=me` | Your numbers; `scope=all` (owner only) adds everyone and a per-person table |

## Project structure

```
rag_assistant.py       the RAG core: ingest, contextual descriptions, embed, hybrid search, refuse, answer, trace
api.py                 web API (FastAPI) around rag_assistant.py
auth.py                sign in with Google, email allowlist, session cookie
store.py               saved chats and the daily counter (PostgreSQL, or memory)
metrics.py             numbers for the metrics page, from Langfuse's Metrics API
benchmark/             retrieval benchmark: document manifest, questions, build and run scripts
tests/                 pytest suite with fake Gemini and Google; store tests also run on PostgreSQL
frontend/              React website (Vite, Vitest): sign-in, documents, chats, metrics
Dockerfile             one image: the built website + the API (used on Azure)
docker-compose.yml     website (nginx) + API locally
.github/workflows/     CI/CD: tests, lint, Docker builds; deploys main to Azure
deploy/                script that copies the keys from .env into Azure secrets
experiments.md         experiment log: every change with before/after numbers
```

## Limitations and next steps

- **Contextual embeddings not measured yet.** The document description is in
  keyword search and measured; putting it into the embeddings means re-embedding
  every chunk, which the free tier's daily limit stopped partway. It runs with
  `python benchmark/run.py --method contextual` once the quota resets.
- **Paraphrased questions** gain nothing from keywords. Next: a reranker, or
  query rewriting.
- **Tuned and tested on the same questions.** The keyword boost was picked on
  this benchmark; a second, unseen question set would confirm it.
- **Tables flatten into text** and scanned PDFs have no text at all. Next: a
  table-aware extractor and OCR as a fallback.
- **One replica only.** Upload progress lives in memory and Chroma on the
  container's disk. Next: vectors in PostgreSQL with pgvector, which would make
  the app stateless.

## What I learned

- **Measure before shipping a technique.** Hybrid search with the textbook
  fusion method made retrieval worse; only measuring showed it, and showed why.
- **Break results down.** The overall gain was small, but by question style
  keywords clearly help shared wording and exact terms and hurt paraphrases.
- **Saying "I don't know" takes two layers.** A threshold stops off-topic
  questions cheaply; near misses score like real ones and need the prompt rule.
- **Real use breaks assumptions.** A threshold tuned on manuals was too strict
  for other documents, and a deployment region blocked the model API.
- **Free tiers fail in their own ways.** Per-text embedding quotas, 20 answers
  a day per model and overloaded models led to quota-aware retries, a fallback
  model, per-user limits and document-level instead of chunk-level context.
- **Fail closed.** The live site refuses to start without its login settings,
  and every database query includes the owner.

## Tech stack

Python 3.12 · Gemini API (`google-genai`) · Chroma · BM25 (own implementation) ·
Langfuse · pypdf · FastAPI · PostgreSQL (Neon, psycopg 3) · Google Identity
Services · React 19 (Vite, Vitest) · Docker · GitHub Actions · Azure Container
Apps · Azure Blob Storage · GitHub Container Registry
