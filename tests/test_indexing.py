from pathlib import Path
from unittest.mock import Mock

import pytest
from chromadb.errors import ChromaError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from pydantic import SecretStr

from archivist.indexing import (
    chunk_id,
    get_embeddings,
    get_existing_vector_store,
    get_vector_store,
    index_chunks,
    remove_obsolete_chunks,
)
from archivist.splitting import split_documents


def make_chunk(text: str, start: int) -> Document:
    return Document(
        page_content=text, metadata={"source": "/notes/a.md", "start_index": start}
    )


def test_chunk_id_is_stable():
    assert chunk_id(make_chunk("x", 42)) == "/notes/a.md:42"


def test_index_chunks_persists_to_disk(tmp_path: Path):
    embeddings = DeterministicFakeEmbedding(size=16)
    store = get_vector_store(embeddings, tmp_path)

    index_chunks(store, [make_chunk("hello", 0), make_chunk("world", 5)])

    reopened = get_vector_store(embeddings, tmp_path)
    assert len(reopened.get()["ids"]) == 2


def test_reindexing_does_not_duplicate(tmp_path: Path):
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)
    chunks = [make_chunk("hello", 0), make_chunk("word", 5)]

    index_chunks(store, chunks)
    index_chunks(store, chunks)

    assert len(store.get()["ids"]) == 2


def test_index_empty_list_is_noop(tmp_path: Path):
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)

    assert index_chunks(store, []) == 0


def test_embeddings_factory_sends_raw_text():
    embeddings = get_embeddings(
        "some-model", "http://localhost:1234/v1", SecretStr("x")
    )

    assert embeddings.check_embedding_ctx_length is False


def test_chunk_id_includes_page():
    chunk = Document(
        page_content="Hello",
        metadata={"source": "/notes/a.pdf", "page": 2, "start_index": 0},
    )

    assert chunk_id(chunk) == "/notes/a.pdf:page=2:0"


def test_indexing_preserves_pages_with_same_start_index(tmp_path: Path):
    pages = [
        Document(
            page_content=text,
            metadata={"source": "/notes/a.pdf", "page": page_number},
        )
        for page_number, text in enumerate(["First page", "Second page"], start=1)
    ]
    chunks = split_documents(pages, chunk_size=100, chunk_overlap=0)
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)

    assert [chunk.metadata["start_index"] for chunk in chunks] == [0, 0]

    index_chunks(store, chunks)
    index_chunks(store, chunks)

    stored = store.get()
    assert len(stored["ids"]) == 2
    assert set(stored["documents"]) == {"First page", "Second page"}
    assert {metadata["page"] for metadata in stored["metadatas"]} == {1, 2}


def test_chunk_id_includes_section():
    chunk = Document(
        page_content="Alpha",
        metadata={
            "source": "/notes/a.epub",
            "section": "a.xhtml",
            "start_index": 0,
        },
    )

    assert chunk_id(chunk) == "/notes/a.epub:section=a.xhtml:0"


def test_indexing_preserves_sections_with_same_start_index(tmp_path: Path):
    sections = [
        Document(
            page_content=text,
            metadata={"source": "/notes/a.epub", "section": section},
        )
        for section, text in [
            ("a.xhtml", "Alpha"),
            ("b.xhtml", "Beta"),
        ]
    ]
    chunks = split_documents(sections, chunk_size=100, chunk_overlap=0)
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)

    assert [chunk.metadata["start_index"] for chunk in chunks] == [0, 0]

    index_chunks(store, chunks)
    index_chunks(store, chunks)

    stored = store.get()
    assert len(stored["ids"]) == 2
    assert set(stored["documents"]) == {"Alpha", "Beta"}
    assert {metadata["section"] for metadata in stored["metadatas"]} == {
        "a.xhtml",
        "b.xhtml",
    }


@pytest.fixture
def cleanup_store(tmp_path):
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)
    index_chunks(store, [make_chunk("Keep", 0), make_chunk("Old tail", 50)])
    store.add_documents(
        [Document(page_content="Other file", metadata={"source": "/notes/other.md"})],
        ids=["other-chunk"],
    )
    return store


@pytest.mark.parametrize(
    ("expected_ids", "removed"),
    [
        ({"/notes/a.md:0", "/notes/a.md:50"}, 0),
        ({"/notes/a.md:0"}, 1),
        (set(), 2),
    ],
)
def test_cleanup_preserves_expected_ids_and_other_source(
    cleanup_store, monkeypatch, expected_ids, removed
):
    store = cleanup_store
    other_before = store.get(
        where={"source": "/notes/other.md"}, include=["documents", "metadatas"]
    )
    delete = Mock(wraps=store.delete)
    monkeypatch.setattr(store, "delete", delete)

    assert remove_obsolete_chunks(store, "/notes/a.md", expected_ids) == removed

    remaining = set(store.get(where={"source": "/notes/a.md"}, include=[])["ids"])
    assert remaining == expected_ids
    assert (
        store.get(
            where={"source": "/notes/other.md"}, include=["documents", "metadatas"]
        )
        == other_before
    )
    if removed == 0:
        delete.assert_not_called()
    else:
        delete.assert_called_once()


def test_cleanup_refuses_missing_expected_ids(cleanup_store, monkeypatch):
    before = cleanup_store.get(include=["documents", "metadatas"])
    delete = Mock(side_effect=AssertionError("delete should not run"))
    monkeypatch.setattr(cleanup_store, "delete", delete)

    with pytest.raises(ValueError, match="Expected chunks are missing"):
        remove_obsolete_chunks(
            cleanup_store, "/notes/a.md", {"/notes/a.md:0", "missing-chunk"}
        )

    delete.assert_not_called()
    assert cleanup_store.get(include=["documents", "metadatas"]) == before


def test_cleanup_propagates_delete_failure(cleanup_store, monkeypatch):
    before = cleanup_store.get(include=["documents", "metadatas"])
    delete = Mock(side_effect=RuntimeError("simulated delete failure"))
    monkeypatch.setattr(cleanup_store, "delete", delete)

    with pytest.raises(RuntimeError, match="simulated delete failure"):
        remove_obsolete_chunks(cleanup_store, "/notes/a.md", {"/notes/a.md:0"})

    delete.assert_called_once_with(ids=["/notes/a.md:50"])
    assert cleanup_store.get(include=["documents", "metadatas"]) == before


def test_cleanup_unknown_empty_source_is_noop(cleanup_store, monkeypatch):
    before = cleanup_store.get(include=["documents", "metadatas"])
    delete = Mock(side_effect=AssertionError("delete should not run"))
    monkeypatch.setattr(cleanup_store, "delete", delete)

    assert remove_obsolete_chunks(cleanup_store, "/notes/unknown.md", set()) == 0

    delete.assert_not_called()
    assert cleanup_store.get(include=["documents", "metadatas"]) == before


def test_existing_store_opens_without_embeddings(tmp_path):
    store = get_vector_store(DeterministicFakeEmbedding(size=16), tmp_path)
    index_chunks(store, [make_chunk("Keep", 0), make_chunk("Remove", 50)])

    reopened = get_existing_vector_store(tmp_path)

    assert reopened.embeddings is None
    assert set(reopened.get(include=[])["ids"]) == {
        "/notes/a.md:0",
        "/notes/a.md:50",
    }
    reopened.delete(ids=["/notes/a.md:50"])
    assert store.get(include=[])["ids"] == ["/notes/a.md:0"]


def test_existing_store_missing_directory_is_not_created(tmp_path):
    path = tmp_path / "missing"

    with pytest.raises(ValueError, match="Vector index is missing"):
        get_existing_vector_store(path)

    assert not path.exists()


def test_existing_store_does_not_create_missing_collection(tmp_path):
    other = Chroma(
        collection_name="other-collection",
        embedding_function=DeterministicFakeEmbedding(size=16),
        persist_directory=str(tmp_path),
    )
    before = {collection.name for collection in other._client.list_collections()}

    with pytest.raises(ChromaError):
        get_existing_vector_store(tmp_path)

    assert {
        collection.name for collection in other._client.list_collections()
    } == before
