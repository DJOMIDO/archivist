from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from archivist.indexing import (
    chunk_id,
    get_vector_store,
    index_chunks,
    remove_obsolete_chunks,
)


def make_chunk(text: str, source: str, start: int) -> Document:
    return Document(
        page_content=text, metadata={"source": source, "start_index": start}
    )


source = "/notes/example.md"
other = "/notes/other.md"

with TemporaryDirectory() as directory:
    store = get_vector_store(DeterministicFakeEmbedding(size=16), Path(directory))
    index_chunks(
        store,
        [
            make_chunk("Original first chunk", source, 0),
            make_chunk("Obsolete tail", source, 50),
            make_chunk("Other document", other, 0),
        ],
    )
    other_before = store.get(
        where={"source": other}, include=["documents", "metadatas"]
    )
    old_ids = set(store.get(where={"source": source}, include=[])["ids"])
    print(f"Before replacement: {len(old_ids)}")

    replacement = [make_chunk("Updated first chunk", source, 0)]
    expected_ids = {chunk_id(chunk) for chunk in replacement}
    index_chunks(store, replacement)
    print(
        f"After upsert: {len(store.get(where={'source': source}, include=[])['ids'])}"
    )

    removed = remove_obsolete_chunks(store, source, expected_ids)

    remaining = store.get(where={"source": source}, include=["documents"])
    assert set(remaining["ids"]) == expected_ids
    assert remaining["documents"] == ["Updated first chunk"]
    assert (
        store.get(where={"source": other}, include=["documents", "metadatas"])
        == other_before
    )
    print(f"Removed stale chunks: {removed}")
    print(f"After cleanup: {len(remaining['ids'])}")
    print("Other source unchanged.")
