import pytest
from langchain_core.documents import Document

from archivist.agent.routing import create_retry_router
from archivist.agent.state import AgentState


@pytest.mark.parametrize(
    ("limit", "count", "found", "expected"),
    [
        (2, 0, True, "finish"),
        (2, 0, False, "rewrite"),
        (2, 1, False, "rewrite"),
        (2, 2, False, "finish"),
        (2, 3, False, "finish"),
        (0, 0, False, "finish"),
    ],
)
def test_retry_router_respects_budget(limit, count, found, expected):
    chunk = Document(
        page_content="Evidence.",
        metadata={"source": "notes.md"},
    )
    state: AgentState = {
        "question": "Question?",
        "messages": [],
        "retrieved": [(chunk, 0.2)] if found else [],
        "rewrite_count": count,
    }

    route = create_retry_router(limit)

    assert route(state) == expected


@pytest.mark.parametrize("limit", [-1, True, 2.0, "2"])
def test_retry_router_rejects_invalid_limits(limit):
    with pytest.raises(ValueError, match="nonnegative integer"):
        create_retry_router(limit)
