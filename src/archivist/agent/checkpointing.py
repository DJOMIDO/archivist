"""Configure checkpoint serialization for project state types."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


def create_checkpoint_serializer() -> JsonPlusSerializer:
    """Allow the project answer and citation types in checkpoint state."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("archivist.qa", "Answer"),
            ("archivist.qa", "Citation"),
        ]
    )


@contextmanager
def open_sqlite_checkpointer(path: Path) -> Iterator[SqliteSaver]:
    """Open a checkpoint database and close its connection after use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, check_same_thread=False)) as conn:
        yield SqliteSaver(conn, serde=create_checkpoint_serializer())
