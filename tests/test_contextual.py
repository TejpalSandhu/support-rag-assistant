"""Contextual retrieval: a description of the whole document travels with every chunk."""

import rag_assistant as rag
from conftest import FAKE_ANSWER, fake_vector

PAGE = "Push the filament until the gears grab it, then confirm on the screen."


def upload(client, name, pdf):
    return client.post("/api/documents", files={"file": (name, pdf, "application/pdf")})


def test_each_chunk_is_embedded_with_the_document_description(client, services, fake_gemini, make_pdf, monkeypatch):
    monkeypatch.setattr(rag, "CONTEXTUAL", True)
    embedded = []
    real_embed = fake_gemini.models.embed_content
    fake_gemini.models.embed_content = lambda model, contents: embedded.extend(contents) or real_embed(model, contents)

    upload(client, "manual.pdf", make_pdf([PAGE]))

    assert fake_gemini.generator.calls == 1          # one description per document
    assert embedded == [f"{FAKE_ANSWER}\n\n{PAGE}"]  # description + chunk
    stored = services.collection.get(include=["documents", "metadatas"])
    assert stored["documents"] == [PAGE]             # users still see the plain chunk
    assert stored["metadatas"][0]["context"] == FAKE_ANSWER


def test_if_the_description_fails_the_file_name_is_used(fake_gemini):
    fake_gemini.generator.error = type("Busy", (Exception,), {"status_code": 503})()
    description = rag.describe_document([{"source": "handbook.pdf", "page": 1, "text": "Leave rules"}], fake_gemini)
    assert description == "An excerpt from the document handbook.pdf."


def test_keyword_search_uses_the_description(tmp_path):
    import chromadb
    collection = chromadb.PersistentClient(path=str(tmp_path / "db")).get_or_create_collection(
        name="ctx", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
    )
    collection.add(
        ids=["lease", "manual"],
        documents=["Notice must be given in writing.", "Notice the blinking light on the screen."],
        embeddings=[fake_vector("notice writing"), fake_vector("notice blinking light screen")],
        metadatas=[
            {"source": "lease.pdf", "page": 1, "owner": "me", "context": "A rental tenancy agreement for a flat."},
            {"source": "manual.pdf", "page": 1, "owner": "me", "context": "A 3D printer user manual."},
        ],
    )
    question = "notice period in my tenancy agreement"
    vector = fake_vector("notice")  # the meaning alone can't tell them apart

    with_context = rag.hybrid_search(collection, question, vector, top_k=1, owner="me")
    assert with_context[0]["id"] == "lease"
    # without the description, no chunk even contains the word "tenancy"
    documents = collection.get(include=["documents"])["documents"]
    assert rag.bm25_rank("tenancy agreement", documents) == []
