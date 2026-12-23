import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from platform import python_version
from shutil import copyfile
from tempfile import TemporaryDirectory

from langchain_core.embeddings import DeterministicFakeEmbedding

from archivist.index_profile import IndexProfile
from archivist.indexing import get_vector_store
from archivist.pipeline import ensure_index_compatible, ingest, remove_document
from archivist.registry import initialize_registry, list_records
from archivist.splitting import SEPARATORS

samples = [
    "hash_sample.txt",
    "lt3-lab1.pdf",
    "sample.docx",
    "sample.html",
    "childrens-literature.epub",
]
profile = IndexProfile(
    embedding_model="offline-deterministic-16",
    embedding_base_url="offline://acceptance",
    chunk_size=1000,
    chunk_overlap=200,
    separators=SEPARATORS,
    python=python_version(),
    packages={},
)

with TemporaryDirectory() as directory:
    root = Path(directory)
    corpus = root / "corpus"
    corpus.mkdir()
    for name in samples:
        copyfile(Path("data") / name, corpus / name)
    markdown = corpus / "long.md"
    markdown.write_text(
        " ".join(f"old-{number}" for number in range(500)), encoding="utf-8"
    )
    store = get_vector_store(DeterministicFakeEmbedding(size=16), root / "chroma")
    with closing(sqlite3.connect(root / "registry.sqlite3")) as registry:
        initialize_registry(registry)
        ensure_index_compatible(store, registry, profile)

        def run_ingest():
            return ingest(
                corpus,
                store,
                1000,
                200,
                ingested_at=datetime.now(UTC),
                registry=registry,
            )

        first = run_ingest()
        assert len(list_records(registry)) == 6
        stored = store.get(include=["documents", "metadatas"])
        assert {item["file_type"] for item in stored["metadatas"]} == {
            "md",
            "txt",
            "pdf",
            "docx",
            "html",
            "epub",
        }
        for metadata in stored["metadatas"]:
            assert {
                "source",
                "content_hash",
                "ingested_at",
                "start_index",
            } <= metadata.keys()
            if metadata["file_type"] == "pdf":
                assert isinstance(metadata["page"], int) and metadata["page"] >= 1
            if metadata["file_type"] == "epub":
                assert metadata["section"]
        print(
            f"Initial import: 6 files, {first.documents} documents, "
            f"{first.chunks} chunks"
        )

        before = tuple(registry.iterdump())
        repeated = run_ingest()
        assert repeated.documents == repeated.chunks == 0
        assert repeated.skipped_files == 6
        assert tuple(registry.iterdump()) == before
        assert store.get(include=["documents", "metadatas"]) == stored
        print("Repeat import: all 6 files skipped; storage unchanged.")

        markdown.write_text("Updated Markdown content.", encoding="utf-8")
        changed = run_ingest()
        assert changed.documents == changed.chunks == 1
        assert changed.skipped_files == 5
        actual = store.get(
            where={"source": str(markdown.resolve())}, include=["documents"]
        )
        assert actual["documents"] == ["Updated Markdown content."]
        print("Shortened Markdown: 1 chunk remains; 5 other files skipped.")

        html = corpus / "sample.html"
        removed = remove_document(str(html.resolve()), store, registry)
        assert removed.records_removed and html.is_file()
        assert len(list_records(registry)) == 5
        restored = run_ingest()
        assert restored.skipped_files == 5
        assert len(list_records(registry)) == 6
        print("Remove and re-import: restored HTML; other files skipped.")
        print("Mixed-format acceptance passed.")
