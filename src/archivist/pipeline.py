"""Wire the RAG steps together; shared by the CLI and (later) the web UI."""

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from archivist.chunk_manifest import build_chunk_manifest
from archivist.index_profile import IndexProfile
from archivist.indexing import chunk_id, index_chunks, remove_obsolete_chunks
from archivist.loaders import find_files, load_file
from archivist.metadata import (
    FileMetadata,
    attach_file_metadata,
    build_file_metadata,
)
from archivist.qa import Answer, answer_question
from archivist.registry import (
    delete_file_records,
    ensure_index_profile,
    get_chunk_manifest,
    get_content_status,
    get_index_profile,
    save_indexed_file,
)
from archivist.retrieval import retrieve
from archivist.splitting import SEPARATORS, split_documents


@dataclass
class IngestResult:
    documents: int
    chunks: int
    skipped_files: int = 0


@dataclass
class RemoveResult:
    chunks: int
    records_removed: bool


def ensure_index_compatible(
    vector_store: Chroma,
    registry: sqlite3.Connection,
    profile: IndexProfile,
) -> bool:
    """Check profile compatibility; return True if a new profile is created."""
    previous = get_index_profile(registry)
    if previous is None and vector_store.get(limit=1, include=[])["ids"]:
        raise ValueError(
            "Vectors exist without an index profile; use a separate index or rebuild it"
        )
    return ensure_index_profile(registry, profile)


def ensure_query_compatible(
    registry: sqlite3.Connection,
    *,
    embedding_model: str,
    embedding_base_url: str,
) -> IndexProfile:
    """Return the stored profile if requested embedding settings match."""
    stored = get_index_profile(registry)
    if stored is None:
        raise ValueError(
            "Index profile is missing; query compatibility cannot be verified"
        )

    requested = (embedding_model, embedding_base_url)
    recorded = (stored.embedding_model, stored.embedding_base_url)
    if requested != recorded:
        raise ValueError("Query embedding configuration does not match the index")

    return stored


def source_manifest_matches(
    vector_store: Chroma, registry: sqlite3.Connection, source: str
) -> bool:
    """Compare a source's saved chunk IDs/text digests with Chroma, read-only."""
    expected = get_chunk_manifest(registry, source)
    if expected is None:
        return False

    result = vector_store.get(where={"source": source}, include=["documents"])
    if result["documents"] is None:
        raise ValueError("Vector store did not return chunk documents")
    actual = build_chunk_manifest(result["ids"], result["documents"])
    return actual == expected


def ingest(
    path: Path,
    vector_store: Chroma,
    chunk_size: int,
    chunk_overlap: int,
    *,
    ingested_at: datetime,
    registry: sqlite3.Connection,
) -> IngestResult:
    """Skip verified unchanged files; index others and save their expected manifests."""
    profile = get_index_profile(registry)
    if profile is not None and (
        profile.chunk_size != chunk_size
        or profile.chunk_overlap != chunk_overlap
        or profile.separators != SEPARATORS
    ):
        raise ValueError("Chunking settings do not match the index profile")

    documents: list[Document] = []
    records: list[FileMetadata] = []
    skipped_files = 0

    for file_path in find_files(path):
        metadata = build_file_metadata(file_path, ingested_at=ingested_at)
        if (
            profile is not None
            and get_content_status(registry, metadata.source, metadata.content_hash)
            == "unchanged"
            and source_manifest_matches(vector_store, registry, metadata.source)
        ):
            skipped_files += 1
            continue
        loaded = load_file(file_path)
        documents.extend(attach_file_metadata(loaded, metadata))
        records.append(metadata)

    if not records:
        return IngestResult(documents=0, chunks=0, skipped_files=skipped_files)

    chunks = split_documents(documents, chunk_size, chunk_overlap)
    ids = [chunk_id(chunk) for chunk in chunks]
    expected = build_chunk_manifest(ids, [chunk.page_content for chunk in chunks])
    manifests: dict[str, dict[str, str]] = {record.source: {} for record in records}
    for identifier, chunk in zip(ids, chunks, strict=True):
        manifests[chunk.metadata["source"]][identifier] = expected[identifier]

    index_chunks(vector_store, chunks)

    for record in records:
        manifest = manifests[record.source]
        remove_obsolete_chunks(vector_store, record.source, set(manifest))
        save_indexed_file(registry, record, manifest)

    return IngestResult(
        documents=len(documents), chunks=len(chunks), skipped_files=skipped_files
    )


def ask(
    question: str,
    vector_store: VectorStore,
    llm: BaseChatModel,
    k: int,
    max_distance: float | None = None,
) -> Answer:
    """Retrieve relevant chunks and answer the question from them."""
    results = retrieve(vector_store, question, k=k, max_distance=max_distance)
    return answer_question(question, [doc for doc, _ in results], llm)


def remove_document(
    source: str, vector_store: Chroma, registry: sqlite3.Connection
) -> RemoveResult:
    """Delete source chunks first, then its registry records; preserve failures."""
    removed = remove_obsolete_chunks(vector_store, source, set())
    if vector_store.get(where={"source": source}, include=[])["ids"]:
        raise ValueError("Source chunks remain; registry records were preserved")
    records_removed = delete_file_records(registry, source)
    return RemoveResult(chunks=removed, records_removed=records_removed)
