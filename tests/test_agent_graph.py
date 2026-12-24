from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore

from archivist.agent.graph import build_agent_graph
from archivist.agent.tools import create_retriever_tool


@pytest.mark.parametrize("use_tool", [False, True], ids=["direct-reply", "search"])
def test_agent_graph_routes_decision(use_tool):
    chunk = Document(
        page_content="Example.",
        metadata={"source": "notes.md", "page": 2},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = [(chunk, 0.2)]
    search = create_retriever_tool(store, k=2)

    model = Mock(spec=Runnable)
    response = AIMessage(content="Hello!")
    if use_tool:
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_documents",
                    "args": {"query": "example"},
                    "id": "search-1",
                    "type": "tool_call",
                }
            ],
        )
    model.invoke.return_value = response
    graph = build_agent_graph(model, search)

    result = graph.invoke(
        {
            "question": "Example question",
            "messages": [HumanMessage(content="Example question")],
            "retrieved": [],
        }
    )

    model.invoke.assert_called_once()
    assert result["question"] == "Example question"
    assert result["messages"][1] == response

    if use_tool:
        store.similarity_search_with_score.assert_called_once_with("example", k=2)
        assert [message.type for message in result["messages"]] == [
            "human",
            "ai",
            "tool",
        ]
        assert result["retrieved"] == [(chunk, 0.2)]
        assert result["messages"][-1].tool_call_id == "search-1"
    else:
        store.similarity_search_with_score.assert_not_called()
        assert [message.type for message in result["messages"]] == ["human", "ai"]
        assert result["retrieved"] == []
