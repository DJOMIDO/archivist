"""Embed chunks and store them in a persistent Chroma vector store."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

COLLECTION_NAME = "archivist"


def get_embeddings(model: str, base_url: str, api_key: SecretStr) -> Embeddings:
    """Create the embedding client for any OpenAI-comptible aerver."""
    return OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key=api_key,
        # Send raw text: local servers don't understand OpenAI's pre-tokenized input.
        check_embedding_ctx_length=False,
    )


def get_vector_store(embeddings: Embeddings, persist_dir: Path) -> Chroma:
    """Open (or create) the persistent Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )


def chunk_id(chunk: Document) -> str:
    """Build a stable ID from source, optional page/section, and position."""
    location = chunk.metadata["source"]
    start = chunk.metadata["start_index"]
    page = chunk.metadata.get("page")
    section = chunk.metadata.get("section")

    if page is not None:
        location = f"{location}:page={page}"
    if section is not None:
        location = f"{location}:section={section}"

    return f"{location}:{start}"


def index_chunks(vector_store: Chroma, chunks: list[Document]) -> int:
    """Embed and upsert chunks; re-indexing the same chunks does not duplicate them."""
    if not chunks:
        return 0
    vector_store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)


def remove_obsolete_chunks(
    vector_store: Chroma, source: str, expected_ids: set[str]
) -> int:
    """Remove unexpected IDs for one source after replacement chunks are written."""
    actual_ids = set(vector_store.get(where={"source": source}, include=[])["ids"])
    if not expected_ids.issubset(actual_ids):
        raise ValueError("Expected chunks are missing; refusing cleanup")
    obsolete = actual_ids - expected_ids
    if obsolete:
        vector_store.delete(ids=sorted(obsolete))
    return len(obsolete)


def get_existing_vector_store(persist_dir: Path) -> Chroma:
    """Open an existing collection for index maintenance without an embedding client."""
    if not (persist_dir / "chroma.sqlite3").is_file():
        raise ValueError("Vector index is missing; registry records were preserved")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=str(persist_dir),
        create_collection_if_not_exists=False,
    )
