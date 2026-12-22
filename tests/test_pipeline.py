import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from archivist import pipeline
from archivist.chunk_manifest import build_chunk_manifest
from archivist.index_profile import IndexProfile
from archivist.indexing import index_chunks
from archivist.metadata import build_file_metadata, hash_file
from archivist.registry import (
    delete_file_records,
    ensure_index_profile,
    get_chunk_manifest,
    get_index_profile,
    get_record,
    initialize_registry,
    save_chunk_manifest,
    save_record,
)
from archivist.splitting import SEPARATORS


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    return Chroma(
        embedding_function=DeterministicFakeEmbedding(size=16),
        persist_directory=str(tmp_path / "chroma"),
    )


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "redis.md").write_text("Redis is an in-memory database.", encoding="utf-8")
    (notes / "git.md").write_text("git rebase rewrites history.", encoding="utf-8")
    return notes


def test_ingest_reports_documents_and_chunks(
    notes: Path, store: Chroma, registry: sqlite3.Connection
):
    result = pipeline.ingest(
        notes,
        store,
        chunk_size=1000,
        chunk_overlap=100,
        ingested_at=datetime(2026, 11, 3, 12, tzinfo=UTC),
        registry=registry,
    )
    assert result == pipeline.IngestResult(documents=2, chunks=2)
    assert len(store.get()["ids"]) == 2


def test_ask_answers_from_ingested_documents(
    notes: Path, store: Chroma, registry: sqlite3.Connection
):
    pipeline.ingest(
        notes,
        store,
        chunk_size=1000,
        chunk_overlap=100,
        ingested_at=datetime(2026, 11, 3, 12, tzinfo=UTC),
        registry=registry,
    )
    llm = FakeListChatModel(responses=["It keeps data in memory [1]."])

    answer = pipeline.ask("Redis is an in-memory database.", store, llm, k=1)

    assert answer.text == "It keeps data in memory [1]."
    assert answer.sources == [str((notes / "redis.md").resolve())]


def test_ingest_persists_file_metadata(
    notes: Path, store: Chroma, tmp_path: Path, registry: sqlite3.Connection
):
    result = pipeline.ingest(
        notes,
        store,
        chunk_size=12,
        chunk_overlap=2,
        ingested_at=datetime(2026, 11, 3, 12, tzinfo=UTC),
        registry=registry,
    )

    reopened = Chroma(
        embedding_function=DeterministicFakeEmbedding(size=16),
        persist_directory=str(tmp_path / "chroma"),
    )
    records = reopened.get(include=["documents", "metadatas"])

    assert result.documents == 2
    assert len(records["ids"]) == result.chunks > 2

    expected_hashes = {str(path.resolve()): hash_file(path) for path in notes.iterdir()}
    assert {metadata["source"] for metadata in records["metadatas"]} == set(
        expected_hashes
    )

    for text, metadata in zip(records["documents"], records["metadatas"], strict=True):
        source = metadata["source"]
        assert metadata["content_hash"] == expected_hashes[source]
        assert metadata["ingested_at"] == "2026-11-03T12:00:00+00:00"
        assert metadata["file_type"] == "md"

        start = metadata["start_index"]
        assert isinstance(start, int)
        assert start >= 0

        original = Path(source).read_text(encoding="utf-8")
        assert text == original[start : start + len(text)]


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(tmp_path / "registry.sqlite3")) as connection:
        initialize_registry(connection)
        yield connection


def test_ingest_persists_registry_records(
    notes: Path,
    store: Chroma,
    registry: sqlite3.Connection,
    tmp_path: Path,
):
    ingested_at = datetime(2026, 11, 3, 12, tzinfo=UTC)
    result = pipeline.ingest(
        notes,
        store,
        chunk_size=1000,
        chunk_overlap=100,
        ingested_at=ingested_at,
        registry=registry,
    )

    assert len(store.get()["ids"]) == result.chunks == 2
    with closing(sqlite3.connect(tmp_path / "registry.sqlite3")) as reopened:
        for path in notes.iterdir():
            expected = build_file_metadata(path, ingested_at=ingested_at)
            assert get_record(reopened, expected.source) == expected
        assert reopened.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2


@pytest.mark.parametrize("has_previous_record", [False, True])
def test_ingest_indexing_failure_preserves_registry(
    notes: Path,
    store: Chroma,
    registry: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    has_previous_record: bool,
):
    path = notes / "redis.md"
    source = str(path.resolve())
    previous = None
    if has_previous_record:
        previous = build_file_metadata(
            path, ingested_at=datetime(2026, 11, 3, 11, tzinfo=UTC)
        )
        save_record(registry, previous)
        path.write_text("Changed Redis content.", encoding="utf-8")

    def fail_indexing(vector_store, chunks):
        raise RuntimeError("simulated indexing failure")

    monkeypatch.setattr(pipeline, "index_chunks", fail_indexing)

    with pytest.raises(RuntimeError, match="simulated indexing failure"):
        pipeline.ingest(
            notes,
            store,
            chunk_size=1000,
            chunk_overlap=100,
            ingested_at=datetime(2026, 11, 3, 12, tzinfo=UTC),
            registry=registry,
        )

    assert get_record(registry, source) == previous
    assert get_record(registry, str((notes / "git.md").resolve())) is None


@pytest.fixture
def profile() -> IndexProfile:
    return IndexProfile(
        embedding_model="test-embedding",
        embedding_base_url="http://localhost:1234/v1",
        chunk_size=1000,
        chunk_overlap=200,
        separators=[" "],
        python="3.13.5",
        packages={},
    )


@pytest.fixture
def populated_store(store: Chroma) -> Chroma:
    store.add_documents(
        [
            Document(
                page_content="Existing content",
                metadata={"source": "/notes/existing.md"},
            )
        ],
        ids=["existing-chunk"],
    )
    return store


def test_ensure_index_compatible_initializes_empty_index(
    store: Chroma, registry: sqlite3.Connection, profile: IndexProfile
):
    assert pipeline.ensure_index_compatible(store, registry, profile) is True
    assert get_index_profile(registry) == profile
    assert store.get(limit=1, include=[])["ids"] == []


def test_ensure_index_compatible_rejects_unprofiled_vectors(
    populated_store: Chroma,
    registry: sqlite3.Connection,
    profile: IndexProfile,
):
    before = populated_store.get(include=["documents", "metadatas"])

    with pytest.raises(ValueError, match="Vectors exist without an index profile"):
        pipeline.ensure_index_compatible(populated_store, registry, profile)

    assert get_index_profile(registry) is None
    assert populated_store.get(include=["documents", "metadatas"]) == before


@pytest.mark.parametrize("profile_changed", [False, True])
def test_existing_index_requires_matching_profile(
    populated_store: Chroma,
    registry: sqlite3.Connection,
    profile: IndexProfile,
    profile_changed: bool,
):
    ensure_index_profile(registry, profile)
    current = (
        IndexProfile.model_validate({**profile.model_dump(), "chunk_size": 800})
        if profile_changed
        else profile
    )
    before = populated_store.get(include=["documents", "metadatas"])

    if profile_changed:
        with pytest.raises(ValueError, match="Index profile changed"):
            pipeline.ensure_index_compatible(populated_store, registry, current)
    else:
        assert (
            pipeline.ensure_index_compatible(populated_store, registry, current)
            is False
        )

    assert get_index_profile(registry) == profile
    assert populated_store.get(include=["documents", "metadatas"]) == before


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("matching", None),
        ("model_changed", "Query embedding configuration does not match the index"),
        ("endpoint_changed", "Query embedding configuration does not match the index"),
        ("missing_profile", "Index profile is missing"),
    ],
)
def test_query_compatibility_is_read_only(
    registry: sqlite3.Connection,
    profile: IndexProfile,
    tmp_path: Path,
    scenario: str,
    expected_error: str | None,
):
    if scenario != "missing_profile":
        ensure_index_profile(registry, profile)

    before = tuple(registry.iterdump())
    embedding_model = (
        "other-embedding" if scenario == "model_changed" else profile.embedding_model
    )
    embedding_base_url = (
        "http://localhost:9999/v1"
        if scenario == "endpoint_changed"
        else profile.embedding_base_url
    )

    registry_uri = (tmp_path / "registry.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(registry_uri, uri=True)) as readonly:
        if expected_error is None:
            restored = pipeline.ensure_query_compatible(
                readonly,
                embedding_model=embedding_model,
                embedding_base_url=embedding_base_url,
            )
            assert restored == profile
        else:
            with pytest.raises(ValueError, match=expected_error):
                pipeline.ensure_query_compatible(
                    readonly,
                    embedding_model=embedding_model,
                    embedding_base_url=embedding_base_url,
                )

        assert readonly.total_changes == 0

    assert tuple(registry.iterdump()) == before


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("missing_manifest", False),
        ("unknown_empty", False),
        ("empty_manifest", True),
        ("empty_manifest_with_vectors", False),
        ("matching", True),
        ("missing_chunk", False),
        ("changed_text", False),
        ("extra_chunk", False),
        ("wrong_id", False),
    ],
)
def test_source_manifest_comparison_is_read_only(
    store, registry, tmp_path, scenario, expected
):
    source = "/notes/first.md"
    ids = ["first-1", "first-2"]
    texts = ["First chunk", "Second chunk"]
    store.add_documents(
        [Document(page_content="Other source", metadata={"source": "/notes/other.md"})],
        ids=["other-1"],
    )
    if scenario not in {"unknown_empty", "empty_manifest"}:
        store.add_documents(
            [
                Document(page_content=text, metadata={"source": source})
                for text in texts
            ],
            ids=ids,
        )

    if scenario not in {"missing_manifest", "unknown_empty"}:
        manifest = (
            {}
            if scenario in {"empty_manifest", "empty_manifest_with_vectors"}
            else build_chunk_manifest(ids, texts)
        )
        save_chunk_manifest(registry, source, manifest)

    if scenario in {"missing_chunk", "wrong_id"}:
        store.delete(ids=["first-2"])
    if scenario in {"changed_text", "extra_chunk", "wrong_id"}:
        changed_id = "first-2" if scenario == "changed_text" else "unexpected"
        store.add_documents(
            [Document(page_content="Unexpected text", metadata={"source": source})],
            ids=[changed_id],
        )

    registry_before = tuple(registry.iterdump())
    vectors_before = store.get(include=["documents", "metadatas"])
    uri = (tmp_path / "registry.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as readonly:
        assert pipeline.source_manifest_matches(store, readonly, source) is expected
        assert readonly.total_changes == 0

    assert tuple(registry.iterdump()) == registry_before
    assert store.get(include=["documents", "metadatas"]) == vectors_before


@pytest.mark.parametrize("corrupt_write", [False, True])
def test_ingest_saves_manifests_from_planned_text(
    notes, store, registry, tmp_path, monkeypatch, corrupt_write
):
    if corrupt_write:

        def write_changed_text(vector_store, chunks):
            for chunk in chunks:
                chunk.page_content = "Unexpected stored text"
            return index_chunks(vector_store, chunks)

        monkeypatch.setattr(pipeline, "index_chunks", write_changed_text)

    pipeline.ingest(
        notes,
        store,
        chunk_size=1000,
        chunk_overlap=100,
        ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
        registry=registry,
    )

    uri = (tmp_path / "registry.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as reopened:
        for path in notes.iterdir():
            source = str(path.resolve())
            expected = build_chunk_manifest(
                [f"{source}:0"], [path.read_text(encoding="utf-8")]
            )
            assert get_chunk_manifest(reopened, source) == expected
            assert pipeline.source_manifest_matches(store, reopened, source) is (
                not corrupt_write
            )


@pytest.mark.parametrize("text", ["", " \n\t "])
def test_ingest_saves_explicit_empty_manifest(tmp_path, store, registry, text):
    path = tmp_path / "empty.md"
    path.write_text(text, encoding="utf-8")
    ingested_at = datetime(2026, 12, 22, 12, tzinfo=UTC)

    result = pipeline.ingest(
        path,
        store,
        chunk_size=1000,
        chunk_overlap=100,
        ingested_at=ingested_at,
        registry=registry,
    )

    source = str(path.resolve())
    assert result == pipeline.IngestResult(documents=1, chunks=0)
    assert get_record(registry, source) == build_file_metadata(path, ingested_at)
    assert get_chunk_manifest(registry, source) == {}
    assert store.get(include=[])["ids"] == []


@pytest.mark.parametrize("has_previous", [False, True])
def test_partial_vector_failure_preserves_file_record_and_manifest(
    tmp_path, store, registry, monkeypatch, has_previous
):
    path = tmp_path / "note.md"
    path.write_text("Original text.", encoding="utf-8")
    if has_previous:
        pipeline.ingest(
            path,
            store,
            chunk_size=1000,
            chunk_overlap=100,
            ingested_at=datetime(2026, 12, 22, 11, tzinfo=UTC),
            registry=registry,
        )
    path.write_text("Changed text.", encoding="utf-8")
    before = tuple(registry.iterdump())

    def fail_after_partial_write(vector_store, chunks):
        vector_store.add_documents(chunks[:1], ids=["partial-chunk"])
        raise RuntimeError("simulated partial vector failure")

    monkeypatch.setattr(pipeline, "index_chunks", fail_after_partial_write)

    with pytest.raises(RuntimeError, match="simulated partial vector failure"):
        pipeline.ingest(
            path,
            store,
            chunk_size=1000,
            chunk_overlap=100,
            ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
            registry=registry,
        )

    assert "partial-chunk" in store.get(include=[])["ids"]
    assert tuple(registry.iterdump()) == before


def test_unchanged_ingest_skips_processing_and_preserves_storage(
    notes, store, registry, profile, monkeypatch
):
    compatible = IndexProfile.model_validate(
        {**profile.model_dump(), "separators": SEPARATORS}
    )
    pipeline.ensure_index_compatible(store, registry, compatible)
    pipeline.ingest(
        notes,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 11, tzinfo=UTC),
        registry=registry,
    )
    before = tuple(registry.iterdump())
    vectors_before = store.get(include=["documents", "metadatas"])
    blocked = []
    for name in ("load_file", "split_documents", "index_chunks"):
        function = Mock(side_effect=AssertionError(f"{name} should not run"))
        monkeypatch.setattr(pipeline, name, function)
        blocked.append(function)

    result = pipeline.ingest(
        notes,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
        registry=registry,
    )

    assert result == pipeline.IngestResult(documents=0, chunks=0, skipped_files=2)
    for function in blocked:
        function.assert_not_called()
    assert tuple(registry.iterdump()) == before
    assert store.get(include=["documents", "metadatas"]) == vectors_before


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_profile",
        "missing_manifest",
        "changed_file",
        "missing_chunk",
        "changed_text",
    ],
)
def test_ingest_reprocesses_files_that_cannot_be_skipped(
    notes, store, registry, profile, monkeypatch, scenario
):
    path = notes / "redis.md"
    source = str(path.resolve())
    compatible = IndexProfile.model_validate(
        {**profile.model_dump(), "separators": SEPARATORS}
    )
    pipeline.ensure_index_compatible(store, registry, compatible)
    pipeline.ingest(
        path,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 11, tzinfo=UTC),
        registry=registry,
    )

    if scenario == "missing_profile":
        with registry:
            registry.execute("DELETE FROM index_profile")
    elif scenario == "missing_manifest":
        with registry:
            registry.execute("DELETE FROM chunk_manifests WHERE source = ?", (source,))
    elif scenario == "changed_file":
        path.write_text("Changed Redis content.", encoding="utf-8")
    elif scenario == "missing_chunk":
        store.delete(ids=[f"{source}:0"])
    else:
        store.add_documents(
            [Document(page_content="Wrong stored text", metadata={"source": source})],
            ids=[f"{source}:0"],
        )

    loader = Mock(wraps=pipeline.load_file)
    monkeypatch.setattr(pipeline, "load_file", loader)
    ingested_at = datetime(2026, 12, 22, 12, tzinfo=UTC)

    result = pipeline.ingest(
        path, store, 1000, 200, ingested_at=ingested_at, registry=registry
    )

    loader.assert_called_once_with(path)
    assert result == pipeline.IngestResult(documents=1, chunks=1, skipped_files=0)
    assert get_record(registry, source) == build_file_metadata(path, ingested_at)
    assert pipeline.source_manifest_matches(store, registry, source) is True


def test_mixed_directory_only_reprocesses_changed_file(
    notes, store, registry, profile, monkeypatch
):
    compatible = IndexProfile.model_validate(
        {**profile.model_dump(), "separators": SEPARATORS}
    )
    pipeline.ensure_index_compatible(store, registry, compatible)
    pipeline.ingest(
        notes,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 11, tzinfo=UTC),
        registry=registry,
    )
    unchanged = str((notes / "git.md").resolve())
    previous = get_record(registry, unchanged)
    vectors_before = store.get(
        where={"source": unchanged}, include=["documents", "metadatas"]
    )
    changed = notes / "redis.md"
    changed.write_text("Changed Redis content.", encoding="utf-8")
    loader = Mock(wraps=pipeline.load_file)
    monkeypatch.setattr(pipeline, "load_file", loader)

    result = pipeline.ingest(
        notes,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
        registry=registry,
    )

    assert result == pipeline.IngestResult(documents=1, chunks=1, skipped_files=1)
    loader.assert_called_once_with(changed)
    assert get_record(registry, unchanged) == previous
    assert (
        store.get(where={"source": unchanged}, include=["documents", "metadatas"])
        == vectors_before
    )


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(800, 200), (1000, 100)])
def test_ingest_rejects_chunking_mismatch_before_loading(
    notes, store, registry, profile, monkeypatch, chunk_size, chunk_overlap
):
    compatible = IndexProfile.model_validate(
        {**profile.model_dump(), "separators": SEPARATORS}
    )
    pipeline.ensure_index_compatible(store, registry, compatible)
    before = tuple(registry.iterdump())
    loader = Mock(side_effect=AssertionError("loader should not run"))
    monkeypatch.setattr(pipeline, "load_file", loader)

    with pytest.raises(ValueError, match="Chunking settings do not match"):
        pipeline.ingest(
            notes,
            store,
            chunk_size,
            chunk_overlap,
            ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
            registry=registry,
        )

    loader.assert_not_called()
    assert tuple(registry.iterdump()) == before
    assert store.get(include=[])["ids"] == []


def test_ingest_indexes_all_chunks_once(notes, store, registry, monkeypatch):
    indexer = Mock(wraps=pipeline.index_chunks)
    monkeypatch.setattr(pipeline, "index_chunks", indexer)

    result = pipeline.ingest(
        notes,
        store,
        1000,
        100,
        ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
        registry=registry,
    )

    indexer.assert_called_once()
    assert indexer.call_args.args[0] is store
    assert len(indexer.call_args.args[1]) == result.chunks == 2


@pytest.mark.parametrize("replacement", ["New short text.", ""])
@pytest.mark.parametrize("fail_delete", [False, True])
def test_changed_file_replacement_and_cleanup_retry(
    tmp_path, store, registry, profile, monkeypatch, replacement, fail_delete
):
    compatible = IndexProfile.model_validate(
        {**profile.model_dump(), "separators": SEPARATORS}
    )
    pipeline.ensure_index_compatible(store, registry, compatible)
    path = tmp_path / "long.md"
    path.write_text(
        " ".join(f"old-{number}" for number in range(500)), encoding="utf-8"
    )
    pipeline.ingest(
        path,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 11, tzinfo=UTC),
        registry=registry,
    )
    source = str(path.resolve())
    assert len(store.get(where={"source": source}, include=[])["ids"]) > 1
    other = "/notes/other.md"
    store.add_documents(
        [Document(page_content="Other document", metadata={"source": other})],
        ids=["other-chunk"],
    )
    other_before = store.get(
        where={"source": other}, include=["documents", "metadatas"]
    )
    before = tuple(registry.iterdump())
    path.write_text(replacement, encoding="utf-8")
    ingested_at = datetime(2026, 12, 22, 12, tzinfo=UTC)

    if fail_delete:
        delete = Mock(side_effect=RuntimeError("simulated cleanup failure"))
        with monkeypatch.context() as patch:
            patch.setattr(store, "delete", delete)
            with pytest.raises(RuntimeError, match="simulated cleanup failure"):
                pipeline.ingest(
                    path,
                    store,
                    1000,
                    200,
                    ingested_at=ingested_at,
                    registry=registry,
                )
            delete.assert_called_once()
        assert tuple(registry.iterdump()) == before

    result = pipeline.ingest(
        path, store, 1000, 200, ingested_at=ingested_at, registry=registry
    )

    expected = (
        build_chunk_manifest([f"{source}:0"], [replacement]) if replacement else {}
    )
    actual = store.get(where={"source": source}, include=["documents"])
    assert result == pipeline.IngestResult(documents=1, chunks=len(expected))
    assert set(actual["ids"]) == set(expected)
    assert actual["documents"] == ([replacement] if replacement else [])
    assert get_chunk_manifest(registry, source) == expected
    assert get_record(registry, source) == build_file_metadata(path, ingested_at)
    assert pipeline.source_manifest_matches(store, registry, source) is True
    assert (
        store.get(where={"source": other}, include=["documents", "metadatas"])
        == other_before
    )

    after = tuple(registry.iterdump())
    repeated = pipeline.ingest(
        path,
        store,
        1000,
        200,
        ingested_at=datetime(2026, 12, 22, 13, tzinfo=UTC),
        registry=registry,
    )
    assert repeated == pipeline.IngestResult(documents=0, chunks=0, skipped_files=1)
    assert tuple(registry.iterdump()) == after


@pytest.fixture
def removal_source(notes, store, registry):
    pipeline.ingest(
        notes,
        store,
        1000,
        100,
        ingested_at=datetime(2026, 12, 22, 12, tzinfo=UTC),
        registry=registry,
    )
    return str((notes / "redis.md").resolve())


@pytest.mark.parametrize("state", ["both", "registry_only", "vectors_only", "missing"])
def test_remove_document_handles_partial_states(
    removal_source, notes, store, registry, state
):
    source = removal_source
    other = str((notes / "git.md").resolve())
    other_before = store.get(
        where={"source": other}, include=["documents", "metadatas"]
    )
    record_before = get_record(registry, other)
    manifest_before = get_chunk_manifest(registry, other)
    original = Path(source).read_bytes()
    if state in {"registry_only", "missing"}:
        store.delete(ids=store.get(where={"source": source}, include=[])["ids"])
    if state in {"vectors_only", "missing"}:
        delete_file_records(registry, source)

    result = pipeline.remove_document(source, store, registry)

    assert result == pipeline.RemoveResult(
        chunks=int(state in {"both", "vectors_only"}),
        records_removed=state in {"both", "registry_only"},
    )
    assert store.get(where={"source": source}, include=[])["ids"] == []
    assert get_record(registry, source) is None
    assert get_chunk_manifest(registry, source) is None
    assert get_record(registry, other) == record_before
    assert get_chunk_manifest(registry, other) == manifest_before
    assert (
        store.get(where={"source": other}, include=["documents", "metadatas"])
        == other_before
    )
    assert Path(source).read_bytes() == original
    assert pipeline.remove_document(source, store, registry) == pipeline.RemoveResult(
        0, False
    )


@pytest.mark.parametrize("silent", [False, True])
def test_vector_removal_failure_preserves_registry_and_allows_retry(
    removal_source, store, registry, monkeypatch, silent
):
    before = tuple(registry.iterdump())
    delete = (
        Mock(return_value=None)
        if silent
        else Mock(side_effect=RuntimeError("simulated vector failure"))
    )
    error = ValueError if silent else RuntimeError
    message = "Source chunks remain" if silent else "simulated vector failure"
    with monkeypatch.context() as patch:
        patch.setattr(store, "delete", delete)
        with pytest.raises(error, match=message):
            pipeline.remove_document(removal_source, store, registry)
        delete.assert_called_once()
    assert tuple(registry.iterdump()) == before

    assert pipeline.remove_document(
        removal_source, store, registry
    ) == pipeline.RemoveResult(1, True)


def test_registry_removal_failure_allows_retry_after_vectors_are_gone(
    removal_source, store, registry
):
    with registry:
        registry.execute(
            """
            CREATE TRIGGER reject_source_delete
            BEFORE DELETE ON documents
            BEGIN
                SELECT RAISE(ABORT, 'simulated registry failure');
            END
            """
        )
    before = tuple(registry.iterdump())

    with pytest.raises(sqlite3.IntegrityError, match="simulated registry failure"):
        pipeline.remove_document(removal_source, store, registry)

    assert store.get(where={"source": removal_source}, include=[])["ids"] == []
    assert tuple(registry.iterdump()) == before
    with registry:
        registry.execute("DROP TRIGGER reject_source_delete")
    assert pipeline.remove_document(
        removal_source, store, registry
    ) == pipeline.RemoveResult(0, True)
    assert get_record(registry, removal_source) is None
    assert get_chunk_manifest(registry, removal_source) is None
