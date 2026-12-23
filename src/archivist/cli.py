"""Command-line interface for Archivist."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from typing import Annotated

import typer
from chromadb.errors import ChromaError
from dotenv import load_dotenv
from langchain_chroma import Chroma
from openai import APIConnectionError

from archivist import pipeline
from archivist.config import Settings, get_settings
from archivist.index_profile import INDEX_PACKAGE_NAMES, IndexProfile
from archivist.indexing import (
    get_embeddings,
    get_existing_vector_store,
    get_vector_store,
)
from archivist.qa import get_chat_model
from archivist.registry import initialize_registry, list_records
from archivist.splitting import SEPARATORS

app = typer.Typer(
    help="Archivist: ask questions about your own documents.",
    no_args_is_help=True,
)


def open_vector_store(settings: Settings) -> Chroma:
    """Open the persistent vector store described by `settings`."""
    embeddings = get_embeddings(
        settings.embedding_model, settings.llm_base_url, settings.llm_api_key
    )
    return get_vector_store(embeddings, settings.storage_dir / "chroma")


@contextmanager
def model_server_errors(settings: Settings) -> Iterator[None]:
    """Turn "model server not running" into a one-line error instead of a traceback."""
    try:
        yield
    except APIConnectionError:
        typer.echo(
            f"Error: cannot reach the model server at {settings.llm_base_url}. "
            "Is the model server running? (e.g. `lms server start`)",
            err=True,
        )
        raise typer.Exit(code=1) from None


@app.callback()
def main() -> None:
    """Archivist: ask questions about your own documents."""
    load_dotenv(dotenv_path=".env")


@app.command()
def config() -> None:
    """Show the effective configuration."""
    settings = get_settings()
    for name, value in settings.model_dump().items():
        typer.echo(f"{name} = {value}")


@app.command()
def ingest(
    path: Annotated[
        Path, typer.Argument(exists=True, help="File or directory to ingest.")
    ],
) -> None:
    """Load, split, embed and store documents so they can be searched."""
    settings = get_settings()
    profile = IndexProfile(
        embedding_model=settings.embedding_model,
        embedding_base_url=settings.llm_base_url,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        python=python_version(),
        packages={name: version(name) for name in INDEX_PACKAGE_NAMES},
    )
    settings.storage_dir.mkdir(parents=True, exist_ok=True)

    with closing(
        sqlite3.connect(settings.storage_dir / "registry.sqlite3")
    ) as registry:
        initialize_registry(registry)
        with model_server_errors(settings):
            store = open_vector_store(settings)
            try:
                pipeline.ensure_index_compatible(store, registry, profile)
            except ValueError as error:
                typer.echo(f"Error: {error}", err=True)
                raise typer.Exit(code=1) from None

            result = pipeline.ingest(
                path,
                store,
                chunk_size=profile.chunk_size,
                chunk_overlap=profile.chunk_overlap,
                ingested_at=datetime.now(UTC),
                registry=registry,
            )

    typer.echo(f"Ingested {result.documents} documents ({result.chunks} chunks).")
    if result.skipped_files:
        typer.echo(f"Skipped {result.skipped_files} unchanged files.")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Your question.")],
    top_k: Annotated[
        int | None, typer.Option(min=1, help="Chunks to retrieve (default: config).")
    ] = None,
) -> None:
    """Answer a question from your documents, with sources."""
    settings = get_settings()
    registry_uri = (
        settings.storage_dir / "registry.sqlite3"
    ).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(registry_uri, uri=True)) as registry:
            pipeline.ensure_query_compatible(
                registry,
                embedding_model=settings.embedding_model,
                embedding_base_url=settings.llm_base_url,
            )
    except sqlite3.Error:
        typer.echo(
            "Error: cannot read the index registry; use a new index or rebuild it.",
            err=True,
        )
        raise typer.Exit(code=1) from None
    except ValueError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    llm = get_chat_model(
        settings.chat_model,
        settings.llm_base_url,
        settings.llm_api_key,
        settings.chat_temperature,
        settings.chat_reasoning_effort,
    )
    with model_server_errors(settings):
        answer = pipeline.ask(
            question,
            open_vector_store(settings),
            llm,
            k=top_k or settings.retrieval_top_k,
            max_distance=settings.retrieval_max_distance,
        )
        typer.echo(answer.text)
    if answer.references:
        typer.echo("\nSources:")
        for reference in answer.references:
            label = reference.source
            if reference.page is not None:
                label = f"{label}, page {reference.page}"
            if reference.section is not None:
                label = f"{label}, section {reference.section}"
            typer.echo(f"  - {label}")


@app.command("list")
def list_documents() -> None:
    """List indexed document records without contacting the model server."""
    settings = get_settings()
    registry_path = settings.storage_dir / "registry.sqlite3"
    if not registry_path.exists():
        typer.echo("No indexed documents.")
        return

    uri = registry_path.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as registry:
            records = list_records(registry)
    except sqlite3.Error:
        typer.echo("Error: cannot read the index registry.", err=True)
        raise typer.Exit(code=1) from None

    if not records:
        typer.echo("No indexed documents.")
        return
    for record in records:
        typer.echo(
            f"{record.source} | {record.content_hash[:12]} | {record.ingested_at}"
        )
    typer.echo(f"Documents: {len(records)}")


@app.command("remove")
def remove_document(
    source: Annotated[
        Path, typer.Argument(help="Source path to remove from the index.")
    ],
) -> None:
    """Remove indexed chunks and records, preserving the original file."""
    settings = get_settings()
    registry_path = settings.storage_dir / "registry.sqlite3"
    if not registry_path.is_file():
        typer.echo("Error: index registry is missing.", err=True)
        raise typer.Exit(code=1)

    canonical_source = str(source.expanduser().resolve())
    uri = registry_path.resolve().as_uri() + "?mode=rw"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as registry:
            registry.execute("SELECT source FROM documents LIMIT 0")
            registry.execute("SELECT source FROM chunk_manifests LIMIT 0")
            store = get_existing_vector_store(settings.storage_dir / "chroma")
            result = pipeline.remove_document(canonical_source, store, registry)
    except (sqlite3.Error, ChromaError, ValueError, RuntimeError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None

    if result.chunks or result.records_removed:
        typer.echo(f"Removed {canonical_source} ({result.chunks} chunks).")
    else:
        typer.echo(f"Document not found in index: {canonical_source}")
