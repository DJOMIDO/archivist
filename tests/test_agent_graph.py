from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore

from archivist.agent.grading import RelevanceGrade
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
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=True,
        reason="Useful evidence.",
    )
    graph = build_agent_graph(model, search, grader)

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
    if use_tool:
        # Keep the existing assertions here.
        grader.invoke.assert_called_once()
    else:
        # Keep the existing assertions here.
        grader.invoke.assert_not_called()


@pytest.mark.parametrize(
    ("verdicts", "expected_indices"),
    [
        ((True, False), [0]),
        ((False, False), []),
        ((), []),
    ],
    ids=["mixed", "all-rejected", "empty-search"],
)
def test_agent_graph_applies_relevance_filter(verdicts, expected_indices):
    pairs = [
        (Document(page_content="One.", metadata={"source": "one.pdf", "page": 2}), 0.2),
        (Document(page_content="Two.", metadata={"source": "two.md"}), 0.7),
    ]
    returned = pairs[: len(verdicts)]
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = returned
    search = create_retriever_tool(store, k=2)

    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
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
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = [
        RelevanceGrade(relevant=value, reason="Example reason.") for value in verdicts
    ]
    graph = build_agent_graph(model, search, grader)
    old = Document(page_content="Old.", metadata={"source": "old.md"})

    result = graph.invoke(
        {
            "question": "Example question",
            "messages": [HumanMessage(content="Example question")],
            "retrieved": [(old, 0.9)],
        }
    )

    assert result["retrieved"] == [pairs[index] for index in expected_indices]
    assert result["messages"][-1].artifact == returned
    assert [message.type for message in result["messages"]] == ["human", "ai", "tool"]
    assert grader.invoke.call_count == len(verdicts)
    store.similarity_search_with_score.assert_called_once_with("example", k=2)
