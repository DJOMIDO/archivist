import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from archivist.chunk_manifest import build_chunk_manifest
from archivist.indexing import get_vector_store
from archivist.metadata import FileMetadata
from archivist.pipeline import RemoveResult, remove_document
from archivist.registry import (
    get_chunk_manifest,
    get_record,
    initialize_registry,
    list_records,
    save_indexed_file,
)

target = "/notes/a.md"
other = "/notes/b.md"

with (
    TemporaryDirectory() as directory,
    closing(sqlite3.connect(":memory:")) as registry,
):
    initialize_registry(registry)
    store = get_vector_store(DeterministicFakeEmbedding(size=16), Path(directory))
    for source in (target, other):
        store.add_documents(
            [Document(page_content="Example text", metadata={"source": source})],
            ids=[f"{source}:0"],
        )
        save_indexed_file(
            registry,
            FileMetadata(source, "a" * 64, "2026-12-22T12:00:00+00:00"),
            build_chunk_manifest([f"{source}:0"], ["Example text"]),
        )
    other_before = store.get(
        where={"source": other}, include=["documents", "metadatas"]
    )
    record_before = get_record(registry, other)
    manifest_before = get_chunk_manifest(registry, other)

    result = remove_document(target, store, registry)

    assert result == RemoveResult(chunks=1, records_removed=True)
    assert store.get(where={"source": target}, include=[])["ids"] == []
    assert get_record(registry, target) is None
    assert get_chunk_manifest(registry, target) is None
    assert get_record(registry, other) == record_before
    assert get_chunk_manifest(registry, other) == manifest_before
    assert (
        store.get(where={"source": other}, include=["documents", "metadatas"])
        == other_before
    )
    assert [record.source for record in list_records(registry)] == [other]
    assert remove_document(target, store, registry) == RemoveResult(0, False)
    print("Removed 1 chunk and its registry records.")
    print("Other source unchanged; repeated removal is a no-op.")
