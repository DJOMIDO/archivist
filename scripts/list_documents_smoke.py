import sqlite3
from contextlib import closing

from archivist.metadata import FileMetadata
from archivist.registry import initialize_registry, list_records, save_record

with closing(sqlite3.connect(":memory:")) as connection:
    initialize_registry(connection)
    for source in ("/notes/b.md", "/notes/a.md"):
        save_record(
            connection,
            FileMetadata(
                source=source,
                content_hash="a" * 64,
                ingested_at="2026-12-22T12:00:00+00:00",
            ),
        )

    before = connection.total_changes
    records = list_records(connection)
    assert connection.total_changes == before
    assert [record.source for record in records] == ["/notes/a.md", "/notes/b.md"]
    for record in records:
        print(f"{record.source} | {record.content_hash[:12]} | {record.ingested_at}")
    print(f"Documents: {len(records)}")
