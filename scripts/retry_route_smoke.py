from langchain_core.documents import Document

from archivist.agent.routing import create_retry_router

chunk = Document(
    page_content="Useful evidence.",
    metadata={"source": "notes.md"},
)

print("limit count found route")
for limit, count, found in (
    (2, 0, True),
    (2, 0, False),
    (2, 2, False),
    (0, 0, False),
):
    route = create_retry_router(limit)
    result = route(
        {
            "question": "Question?",
            "messages": [],
            "retrieved": [(chunk, 0.2)] if found else [],
            "rewrite_count": count,
        }
    )
    print(limit, count, found, result)
