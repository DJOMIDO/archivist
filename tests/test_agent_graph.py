from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore

from archivist.agent.grading import RelevanceGrade
from archivist.agent.graph import build_agent_graph
from archivist.agent.rewriting import RewrittenQuery
from archivist.agent.tools import create_retriever_tool
from archivist.qa import Answer, Citation


@pytest.fixture
def answer_model():
    return FakeListChatModel(responses=["Generated answer. [1]"])


@pytest.mark.parametrize("use_tool", [False, True], ids=["direct-reply", "search"])
def test_agent_graph_routes_decision(use_tool, answer_model):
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
    rewriter = Mock(spec=Runnable)
    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=0
    )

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
            "ai",
        ]
        assert result["messages"][-2].tool_call_id == "search-1"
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
def test_agent_graph_applies_relevance_filter(verdicts, expected_indices, answer_model):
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
    rewriter = Mock(spec=Runnable)
    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=0
    )
    old = Document(page_content="Old.", metadata={"source": "old.md"})

    result = graph.invoke(
        {
            "question": "Example question",
            "messages": [HumanMessage(content="Example question")],
            "retrieved": [(old, 0.9)],
        }
    )

    assert result["retrieved"] == [pairs[index] for index in expected_indices]
    assert result["messages"][-2].artifact == returned
    assert [message.type for message in result["messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
    ]
    assert grader.invoke.call_count == len(verdicts)
    store.similarity_search_with_score.assert_called_once_with("example", k=2)


def test_agent_graph_resets_previous_turn_state(answer_model):
    store = Mock(spec=VectorStore)
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    response = AIMessage(content="Hello!")
    model.invoke.return_value = response
    grader = Mock(spec=Runnable)
    rewriter = Mock(spec=Runnable)
    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=0
    )

    history = [
        HumanMessage(content="Old question"),
        AIMessage(content="Old answer"),
        HumanMessage(content="New question"),
    ]
    old = Document(page_content="Old.", metadata={"source": "old.md"})

    result = graph.invoke(
        {
            "question": "New question",
            "messages": history,
            "query": "old query",
            "retrieved": [(old, 0.8)],
            "rewrite_count": 2,
            "answer": Answer(text="Old answer", sources=["old.md"]),
        }
    )

    assert result["query"] == "New question"
    assert result["retrieved"] == []
    assert result["rewrite_count"] == 0
    assert result["messages"] == [*history, response]
    assert result["answer"] is None
    model.invoke.assert_called_once()
    store.similarity_search_with_score.assert_not_called()
    grader.invoke.assert_not_called()


def test_agent_graph_stops_after_successful_retry(answer_model):
    unrelated = Document(
        page_content="Unrelated.",
        metadata={"source": "other.md"},
    )
    useful = Document(
        page_content="Useful.",
        metadata={"source": "notes.pdf", "page": 2},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.side_effect = [
        [(unrelated, 0.1)],
        [(useful, 0.2)],
    ]
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "initial query"},
                "id": "initial-search",
                "type": "tool_call",
            }
        ],
    )
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = [
        RelevanceGrade(relevant=False, reason="No useful evidence."),
        RelevanceGrade(relevant=True, reason="Useful evidence."),
    ]
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = RewrittenQuery(query="retry query")
    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=2
    )

    result = graph.invoke(
        {
            "question": "Original question?",
            "messages": [HumanMessage(content="Original question?")],
        }
    )

    assert result["question"] == "Original question?"
    assert result["query"] == "retry query"
    assert result["rewrite_count"] == 1
    assert result["retrieved"] == [(useful, 0.2)]
    assert store.similarity_search_with_score.call_args_list == [
        call("initial query", k=2),
        call("retry query", k=2),
    ]
    model.invoke.assert_called_once()
    rewriter.invoke.assert_called_once()
    assert grader.invoke.call_count == 2
    assert [message.type for message in result["messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
        "tool",
        "ai",
    ]
    assert (
        result["messages"][-2].tool_call_id
        == result["messages"][-3].tool_calls[0]["id"]
    )


@pytest.mark.parametrize("limit", [0, 1, 2, 6])
@pytest.mark.parametrize("with_results", [False, True], ids=["empty", "rejected"])
def test_agent_graph_stops_when_rewrite_budget_is_exhausted(
    limit, with_results, answer_model
):
    chunk = Document(
        page_content="Unrelated.",
        metadata={"source": "other.md"},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = (
        [(chunk, 0.2)] if with_results else []
    )
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "initial query"},
                "id": "initial-search",
                "type": "tool_call",
            }
        ],
    )
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=False,
        reason="No useful evidence.",
    )
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.side_effect = [
        RewrittenQuery(query=f"retry-{number}") for number in range(1, limit + 1)
    ]
    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=limit
    )

    result = graph.invoke(
        {
            "question": "Question?",
            "messages": [HumanMessage(content="Question?")],
        }
    )

    assert result["rewrite_count"] == limit
    assert result["retrieved"] == []
    assert store.similarity_search_with_score.call_args_list == [
        call("initial query", k=2),
        *[call(f"retry-{number}", k=2) for number in range(1, limit + 1)],
    ]
    model.invoke.assert_called_once()
    assert rewriter.invoke.call_count == limit
    assert grader.invoke.call_count == (limit + 1 if with_results else 0)
    assert [message.type for message in result["messages"]] == (
        ["human"] + ["ai", "tool"] * (limit + 1) + ["ai"]
    )

    requests = result["messages"][1:-1:2]
    responses = result["messages"][2:-1:2]
    ids = [request.tool_calls[0]["id"] for request in requests]
    assert [response.tool_call_id for response in responses] == ids
    assert len(set(ids)) == limit + 1


@pytest.mark.parametrize("stage", ["rewrite", "search", "grade"])
def test_agent_graph_propagates_retry_failures(stage, answer_model):
    chunk = Document(
        page_content="Example.",
        metadata={"source": "notes.md"},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.side_effect = [
        [],
        [(chunk, 0.2)],
    ]
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "initial query"},
                "id": "initial-search",
                "type": "tool_call",
            }
        ],
    )
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=True,
        reason="Useful evidence.",
    )
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = RewrittenQuery(query="retry query")

    if stage == "rewrite":
        rewriter.invoke.side_effect = RuntimeError("Retry failed")
    elif stage == "search":
        store.similarity_search_with_score.side_effect = [
            [],
            RuntimeError("Retry failed"),
        ]
    else:
        grader.invoke.side_effect = RuntimeError("Retry failed")

    graph = build_agent_graph(
        model, search, grader, rewriter, answer_model, max_rewrites=2
    )

    with pytest.raises(RuntimeError, match="Retry failed"):
        graph.invoke(
            {
                "question": "Question?",
                "messages": [HumanMessage(content="Question?")],
            }
        )

    model.invoke.assert_called_once()
    rewriter.invoke.assert_called_once()
    assert store.similarity_search_with_score.call_count == (
        1 if stage == "rewrite" else 2
    )
    assert grader.invoke.call_count == (1 if stage == "grade" else 0)


@pytest.mark.parametrize("keep", [True, False], ids=["answer", "refuse"])
def test_agent_graph_answers_from_filtered_context(keep):
    discarded = Document(
        page_content="Discarded fact.",
        metadata={"source": "discarded.md"},
    )
    useful = Document(
        page_content="Kept fact.",
        metadata={"source": "kept.pdf", "page": 2},
    )
    raw = [(discarded, 0.1), (useful, 0.2)]
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = raw
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "lookup"},
                "id": "search-1",
                "type": "tool_call",
            }
        ],
    )
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = [
        RelevanceGrade(relevant=False, reason="No useful evidence."),
        RelevanceGrade(relevant=keep, reason="Example reason."),
    ]
    rewriter = Mock(spec=Runnable)
    llm = FakeListChatModel(
        responses=["Kept fact. [1]"] if keep else [],
    )
    graph = build_agent_graph(model, search, grader, rewriter, llm, max_rewrites=0)

    result = graph.invoke(
        {
            "question": "Question?",
            "messages": [HumanMessage(content="Question?")],
        }
    )

    if keep:
        expected = Answer(
            text="Kept fact. [1]",
            sources=["kept.pdf"],
            references=[Citation(source="kept.pdf", page=2)],
        )
    else:
        expected = Answer(
            text="I couldn't find this in your documents.",
            sources=[],
        )

    assert result["answer"] == expected
    assert result["retrieved"] == ([(useful, 0.2)] if keep else [])
    assert result["messages"][-2].artifact == raw
    assert result["messages"][-1].type == "ai"
    assert result["messages"][-1].content == expected.text
    assert result["rewrite_count"] == 0
    assert grader.invoke.call_count == 2
    rewriter.invoke.assert_not_called()
    store.similarity_search_with_score.assert_called_once_with("lookup", k=2)


def test_agent_graph_propagates_generation_failure(answer_model, monkeypatch):
    chunk = Document(
        page_content="Fact.",
        metadata={"source": "notes.md"},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = [(chunk, 0.2)]
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "lookup"},
                "id": "search-1",
                "type": "tool_call",
            }
        ],
    )
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=True,
        reason="Useful evidence.",
    )
    rewriter = Mock(spec=Runnable)
    graph = build_agent_graph(
        model,
        search,
        grader,
        rewriter,
        answer_model,
        max_rewrites=0,
    )
    invoke = Mock(side_effect=RuntimeError("Generation failed"))
    monkeypatch.setattr(FakeListChatModel, "invoke", invoke)

    with pytest.raises(RuntimeError, match="Generation failed"):
        graph.invoke(
            {
                "question": "Question?",
                "messages": [HumanMessage(content="Question?")],
            }
        )

    invoke.assert_called_once()
    model.invoke.assert_called_once()
    store.similarity_search_with_score.assert_called_once_with("lookup", k=2)
    grader.invoke.assert_called_once()
    rewriter.invoke.assert_not_called()
