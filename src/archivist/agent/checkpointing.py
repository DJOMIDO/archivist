"""Configure checkpoint serialization for project state types."""

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer


def create_checkpoint_serializer() -> JsonPlusSerializer:
    """Allow the project answer and citation types in checkpoint state."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("archivist.qa", "Answer"),
            ("archivist.qa", "Citation"),
        ]
    )
