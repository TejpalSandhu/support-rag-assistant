"""Keyword search (BM25), hybrid search, and the benchmark's evidence matching."""

import chromadb
import pytest

import rag_assistant as rag
from conftest import fake_vector

from benchmark.run import contains_evidence, normalize, retrieval_table


def test_keyword_tokens_join_words_broken_at_line_ends():
    # two-column PDFs split words with a hyphen at the end of a line
    assert rag.keyword_tokens("We fo- cus on the PR.AA code") == ["we", "focus", "pr", "aa", "code"]


def test_bm25_prefers_rare_matching_words():
    documents = [
        "the printer prints and the printer prints again",
        "error code 17505 means the thermistor is disconnected",
        "the printer has a heated bed",
    ]
    ranking = [index for index, _ in rag.bm25_rank("what does error 17505 mean", documents)]
    assert ranking[0] == 1
    assert 0 not in ranking  # no shared meaningful word, so not returned at all
    assert rag.bm25_rank("anything", []) == []


@pytest.fixture
def library(tmp_path):
    collection = chromadb.PersistentClient(path=str(tmp_path / "db")).get_or_create_collection(
        name="hybrid", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
    )
    texts = {
        "a": "General safety advice: keep the printer away from children and pets.",
        "b": "Category PR.AA covers identity management, authentication and access control.",
        "c": "Printing advice: clean the sheet, keep the room warm, avoid drafts near the printer.",
    }
    collection.add(
        ids=list(texts),
        documents=list(texts.values()),
        embeddings=[fake_vector(t) for t in texts.values()],
        metadatas=[{"source": f"{key}.pdf", "page": 1, "owner": "me@x.com"} for key in texts],
    )
    return collection


def test_hybrid_finds_an_exact_code_that_vector_search_ranks_low(library, monkeypatch):
    # fake vectors are far apart, so use a big boost to show the mechanism
    monkeypatch.setattr(rag, "KEYWORD_BOOST", 1.0)
    question = "What is PR.AA?"
    # a query vector that points at the generic advice, as weak embeddings sometimes do
    misleading = fake_vector("general printing advice printer safety")
    vector_only = rag.search(library, misleading, top_k=1, owner="me@x.com")
    hybrid = rag.hybrid_search(library, question, misleading, top_k=1, owner="me@x.com")

    assert vector_only[0]["id"] != "b"
    assert hybrid[0]["id"] == "b"           # the clear keyword match lifts it to the top
    assert "score" in hybrid[0]              # still has its cosine similarity for refusals


def test_hybrid_only_searches_the_owners_chunks(library):
    assert rag.hybrid_search(library, "PR.AA", fake_vector("PR.AA"), owner="someone@else.com") == []


def test_benchmark_evidence_matching():
    assert normalize("An- swer is $5,250!") == "answer is 5 250"
    assert contains_evidence("Exempt up to $5,250 of benefits each year.", "up to $5,250 of benefits")
    assert not contains_evidence("Exempt up to $5,250", "up to $6,000")


def test_benchmark_retrieval_table():
    rows = [{"type": "law", "rank": 1}, {"type": "law", "rank": 4}, {"type": "law", "rank": None}]
    [law, overall] = retrieval_table(rows)
    assert law["hit@1"] == pytest.approx(1 / 3)
    assert law["hit@5"] == pytest.approx(2 / 3)
    assert law["mrr"] == pytest.approx((1 + 1 / 4) / 3)
    assert overall["type"] == "ALL"
