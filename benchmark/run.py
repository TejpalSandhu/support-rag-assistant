"""
Run the retrieval benchmark through the same code the website uses.

    python benchmark/build.py          # once: download the documents
    python benchmark/run.py --check    # check every label (no API calls)
    python benchmark/run.py --method vector           # also: hybrid, contextual-keywords, contextual
                                                  # -> benchmark/results_<method>.md

The documents are indexed like a website upload (index_pdf with an owner)
into their own Chroma collection, then every question is searched across
the whole library, as a user with nine PDFs would. A question counts as
found at rank k if the k-th result is from the right file and contains the
evidence quote. Nothing here calls the answer model, so it only uses
embedding quota: about 750 chunks once, then about 90 questions per run.
"""

import argparse
import functools
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import rag_assistant as rag  # noqa: E402

PDFS = HERE / "pdfs"
CACHE = HERE / ".cache"
OWNER = "benchmark@local"
SEARCH_DEPTH = 10  # results looked at per question (for MRR@10)
THRESHOLDS = [0.50, 0.55, 0.60, 0.631, 0.65, 0.70]

METHODS = {
    "vector": "baseline: vector search",
    "hybrid": "hybrid search (vector + BM25 keyword boost)",
    "contextual-keywords": "hybrid + document description in keyword search",
    "contextual": "contextual retrieval (description in keyword search and embeddings)",
}


# --- labels ---

def normalize(text: str) -> str:
    """Lowercase words only; words split by a hyphen at a line break are joined.

    'An- swer' -> 'answer', 'self-contained' -> 'self contained', '$5,250' -> '5 250'
    """
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def contains_evidence(chunk_text: str, evidence: str) -> bool:
    return normalize(evidence) in normalize(chunk_text)


def load_questions() -> list[dict]:
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]
    types = {d["file"]: d["type"] for d in json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))["documents"]}
    for q in questions:
        q["type"] = types[q["doc"]]
        q["answerable"] = q.get("evidence") is not None
    return questions


@functools.cache
def document_chunks(name: str) -> list[dict]:
    """A document's chunks, exactly as the app makes them (reading PDFs is slow, so once)."""
    return rag.chunk_documents(rag.load_pdf_pages(PDFS / name))


def check_labels(questions: list[dict]) -> list[str]:
    """Every evidence quote must sit inside one chunk of the stated file and page."""
    problems = []
    for q in questions:
        if not q["answerable"]:
            continue
        on_page = [c for c in document_chunks(q["doc"]) if c["page"] == q["page"]]
        if not any(contains_evidence(c["text"], q["evidence"]) for c in on_page):
            problems.append(f"{q['doc']} p{q['page']}: evidence not found in one chunk: {q['evidence']!r}")
    return problems


# --- indexing and search ---

def open_benchmark_collection(contextual: bool):
    # contextual chunks have different vectors, so they get their own collection
    prefix = "benchctx_" if contextual else "bench_"
    return rag.open_collection(prefix + rag.collection_name(rag.CHUNK_SIZE, rag.CHUNK_OVERLAP))


def document_contexts(client) -> dict[str, str]:
    """One description per document (one model call each), saved so every run uses the same."""
    cache_file = CACHE / "contexts.json"
    contexts = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for path in sorted(PDFS.glob("*.pdf")):
        if path.name not in contexts:
            contexts[path.name] = rag.describe_document(rag.load_pdf_pages(path), client)
            print(f"Described {path.name}: {contexts[path.name]}")
            CACHE.mkdir(exist_ok=True)
            cache_file.write_text(json.dumps(contexts, indent=1), encoding="utf-8")
    return contexts


def index_documents(collection, client, contexts: dict[str, str] | None) -> None:
    rag.CONTEXTUAL = contexts is not None
    indexed = rag.list_documents(collection, OWNER)
    for path in sorted(PDFS.glob("*.pdf")):
        expected = len(document_chunks(path.name))
        if indexed.get(path.name) == expected:
            continue
        print(f"Indexing {path.name} ({expected} chunks)...")
        rag.index_pdf(path, collection, client, OWNER, context=(contexts or {}).get(path.name))


def add_contexts_for_keywords(collection, contexts: dict[str, str]) -> None:
    """Store the descriptions next to the existing chunks (no new embeddings)."""
    for source, context in contexts.items():
        stored = collection.get(where=rag.one_file(OWNER, source), include=["metadatas"])
        if stored["ids"] and stored["metadatas"][0].get("context") != context:
            collection.update(ids=stored["ids"], metadatas=[m | {"context": context} for m in stored["metadatas"]])


def question_vectors(questions: list[dict], client) -> list[list[float]]:
    """Embed the questions, reusing earlier runs' vectors (saves quota)."""
    cache_file = CACHE / "question_vectors.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    key = lambda q: f"{rag.EMBEDDING_MODEL}|{q['question']}"  # noqa: E731
    missing = [q["question"] for q in questions if key(q) not in cache]
    for start in range(0, len(missing), rag.EMBED_BATCH_SIZE):
        batch = missing[start:start + rag.EMBED_BATCH_SIZE]
        for text, vector in zip(batch, rag.embed_with_retry(batch, client)):
            cache[f"{rag.EMBEDDING_MODEL}|{text}"] = vector
        CACHE.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return [cache[key(q)] for q in questions]


def evidence_rank(results: list[dict], q: dict) -> int | None:
    """1-based rank of the first result from the right file containing the evidence."""
    for rank, chunk in enumerate(results, start=1):
        if chunk["source"] == q["doc"] and contains_evidence(chunk["text"], q["evidence"]):
            return rank
    return None


# --- scoring ---

def retrieval_table(rows: list[dict], by: str = "type") -> list[dict]:
    """hit@1/3/5 and MRR@10 per document type (or question style), plus all together."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[by]].append(row["rank"])
        groups["ALL"].append(row["rank"])
    table = []
    for name, ranks in sorted(groups.items(), key=lambda item: (item[0] == "ALL", item[0])):
        n = len(ranks)
        table.append({
            "type": name, "questions": n,
            **{f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5)},
            "mrr": sum(1 / r for r in ranks if r) / n,
        })
    return table


def threshold_table(scored: list[dict]) -> list[dict]:
    """At each threshold: share of answerable questions passed, unanswerable refused."""
    answerable = [s["best"] for s in scored if s["answerable"]]
    unanswerable = [s["best"] for s in scored if not s["answerable"]]
    return [{
        "threshold": t,
        "answered": sum(1 for b in answerable if b >= t) / len(answerable),
        "refused": sum(1 for b in unanswerable if b < t) / len(unanswerable),
    } for t in THRESHOLDS]


def write_report(retrieval: list[dict], by_style: list[dict], thresholds: list[dict], misses: list[str], label: str) -> str:
    lines = [
        f"# Benchmark results: {label}",
        "",
        f"Run: {time.strftime('%Y-%m-%d %H:%M')} | chunks {rag.CHUNK_SIZE} words, {rag.CHUNK_OVERLAP} overlap "
        f"| top {rag.TOP_K} | {rag.EMBEDDING_MODEL}",
        "",
        "## Retrieval (evidence chunk found, searching all 9 documents)",
        "",
        "| document type | questions | hit@1 | hit@3 | hit@5 | MRR@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in retrieval:
        name = f"**{r['type']}**" if r["type"] == "ALL" else r["type"]
        lines.append(f"| {name} | {r['questions']} | {r['hit@1']:.0%} | {r['hit@3']:.0%} | "
                     f"{r['hit@5']:.0%} | {r['mrr']:.2f} |")
    lines += ["", "## Retrieval by question style", "",
              "| style | questions | hit@1 | hit@3 | hit@5 | MRR@10 |", "|---|---:|---:|---:|---:|---:|"]
    for r in by_style:
        if r["type"] != "ALL":
            lines.append(f"| {r['type']} | {r['questions']} | {r['hit@1']:.0%} | {r['hit@3']:.0%} | "
                         f"{r['hit@5']:.0%} | {r['mrr']:.2f} |")
    lines += ["", "## Refusal threshold (best-match score)", "",
              "| MIN_SCORE | answerable passed | unanswerable refused |", "|---:|---:|---:|"]
    for t in thresholds:
        lines.append(f"| {t['threshold']:.3f} | {t['answered']:.0%} | {t['refused']:.0%} |")
    lines += ["", "## Not in the top 5", ""] + [f"- {m}" for m in misses or ["none"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only check the labels (no API calls)")
    parser.add_argument("--method", choices=list(METHODS), default="vector", help="what to measure")
    parser.add_argument("--label", help="name of this run in the report (default: the method)")
    parser.add_argument("--keyword-boost", type=float, help="override KEYWORD_BOOST for hybrid methods")
    parser.add_argument("--keyword-depth", type=int, help="override KEYWORD_DEPTH for hybrid methods")
    args = parser.parse_args()

    questions = load_questions()
    problems = check_labels(questions)
    if problems:
        sys.exit("Label problems:\n" + "\n".join(problems))
    answerable = sum(q["answerable"] for q in questions)
    print(f"Labels OK: {len(questions)} questions ({answerable} answerable) over {len({q['doc'] for q in questions})} documents.")
    if args.check:
        return

    rag.BACKUP_DIR = CACHE / "backups"  # keep benchmark backups apart from the website's
    if args.keyword_boost is not None:
        rag.KEYWORD_BOOST = args.keyword_boost
    if args.keyword_depth is not None:
        rag.KEYWORD_DEPTH = args.keyword_depth
    client = rag.make_gemini_client()
    contextual = args.method == "contextual"
    contexts = document_contexts(client) if args.method.startswith("contextual") else None
    collection = open_benchmark_collection(contextual)
    index_documents(collection, client, contexts if contextual else None)
    if args.method == "contextual-keywords":
        add_contexts_for_keywords(collection, contexts)

    rows, scored, misses = [], [], []
    for q, vector in zip(questions, question_vectors(questions, client)):
        if args.method == "vector":
            results = rag.search(collection, vector, top_k=SEARCH_DEPTH, owner=OWNER)
        else:
            results = rag.hybrid_search(
                collection, q["question"], vector, top_k=SEARCH_DEPTH, owner=OWNER,
                use_context=args.method != "hybrid",
            )
        best = max((chunk["score"] for chunk in results), default=0.0)
        scored.append({"answerable": q["answerable"], "best": best})
        if q["answerable"]:
            rank = evidence_rank(results, q)
            rows.append({"type": q["type"], "style": q["style"], "rank": rank})
            if not rank or rank > 5:
                top = results[0]
                misses.append(f"[{q['type']}/{q['style']}] {q['question']} -> rank {rank or '>10'}; "
                              f"top hit: {top['source']} p{top['page']}")

    label = args.label or METHODS[args.method]
    report = write_report(retrieval_table(rows), retrieval_table(rows, by="style"), threshold_table(scored), misses, label)
    (HERE / f"results_{args.method}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    try:
        main()
    except rag.DailyQuotaError as error:
        sys.exit(f"Stopped: {error} Run the same command again later to continue.")
