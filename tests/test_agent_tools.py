from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from archivist.agent.tools import create_retriever_tool


def test_retriever_tool_filters_results_and_preserves_artifacts():
    nearby = Document(
        page_content="Unchanged files are skipped.",
        metadata={"source": "notes.md", "page": 2},
    )
    distant = Document(
        page_content="Unrelated passage.",
        metadata={"source": "other.md"},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = [
        (nearby, 0.2),
        (distant, 0.9),
    ]
    search = create_retriever_tool(store, k=2, max_distance=0.5)

    message = search.invoke(
        {
            "name": "search_documents",
            "args": {"query": "unchanged files"},
            "id": "search-1",
            "type": "tool_call",
        }
    )

    store.similarity_search_with_score.assert_called_once_with("unchanged files", k=2)
    assert set(search.args) == {"query"}
    assert search.args["query"]["type"] == "string"
    assert message.content == (
        "[1] (from notes.md, page 2)\nUnchanged files are skipped."
    )
    assert message.artifact == [(nearby, 0.2)]
    assert message.tool_call_id == "search-1"


@pytest.mark.parametrize("distance", [None, 0.9], ids=["empty", "all-filtered"])
def test_retriever_tool_returns_empty_artifact(distance):
    chunk = Document(
        page_content="Unrelated passage.",
        metadata={"source": "other.md"},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = (
        [] if distance is None else [(chunk, distance)]
    )
    search = create_retriever_tool(store, k=2, max_distance=0.5)

    message = search.invoke(
        {
            "name": "search_documents",
            "args": {"query": "missing topic"},
            "id": "search-empty",
            "type": "tool_call",
        }
    )

    assert message.content == "No relevant passages found."
    assert message.artifact == []
    assert message.tool_call_id == "search-empty"
    store.similarity_search_with_score.assert_called_once_with("missing topic", k=2)


def test_retriever_tool_propagates_store_errors():
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.side_effect = RuntimeError("Store unavailable")
    search = create_retriever_tool(store, k=2)

    with pytest.raises(RuntimeError, match="Store unavailable"):
        search.invoke({"query": "indexing"})

    store.similarity_search_with_score.assert_called_once_with("indexing", k=2)
