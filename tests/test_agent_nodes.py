import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from archivist.agent.grading import RelevanceGrade
from archivist.agent.nodes import (
    DECISION_SYSTEM_PROMPT,
    collect_results,
    create_decision_node,
    create_generation_node,
    create_grading_node,
    create_rewrite_node,
    prepare_turn,
)
from archivist.agent.rewriting import RewrittenQuery
from archivist.agent.state import AgentState
from archivist.agent.tools import create_retriever_tool
from archivist.qa import Answer, Citation


def test_collect_results_uses_only_latest_batch_in_order():
    old = Document(page_content="Old.", metadata={"source": "old.md"})
    first = Document(
        page_content="First.",
        metadata={"source": "first.pdf", "page": 2},
    )
    second = Document(
        page_content="Second.",
        metadata={"source": "second.epub", "section": "chapter.xhtml"},
    )

    def tool_result(call_id, results):
        return ToolMessage(
            content="Search output.",
            name="search_documents",
            tool_call_id=call_id,
            artifact=results,
        )

    state: AgentState = {
        "question": "New question",
        "retrieved": [(old, 0.8)],
        "messages": [
            tool_result("old-search", [(old, 0.8)]),
            AIMessage(content=""),
            tool_result("search-1", [(first, 0.2)]),
            tool_result("search-2", [(second, 0.3)]),
        ],
    }

    update = collect_results(state)

    assert update == {"retrieved": [(first, 0.2), (second, 0.3)]}
    assert state["retrieved"] == [(old, 0.8)]
    assert len(state["messages"]) == 4


def test_collect_results_returns_empty_update_for_empty_search():
    old = Document(page_content="Old.", metadata={"source": "old.md"})
    state: AgentState = {
        "question": "Missing topic",
        "retrieved": [(old, 0.8)],
        "messages": [
            ToolMessage(
                content="No relevant passages found.",
                name="search_documents",
                tool_call_id="search-empty",
                artifact=[],
            )
        ],
    }

    assert collect_results(state) == {"retrieved": []}


@pytest.mark.parametrize("messages", [[], [AIMessage(content="Hello")]])
def test_collect_results_rejects_missing_tool_messages(messages):
    state: AgentState = {"question": "Hello", "messages": messages}

    with pytest.raises(ValueError, match="Expected search_documents tool results"):
        collect_results(state)


@pytest.mark.parametrize(
    ("name", "status", "artifact"),
    [
        ("other_tool", "success", []),
        ("search_documents", "error", []),
        ("search_documents", "success", None),
    ],
)
def test_collect_results_rejects_invalid_tool_results(name, status, artifact):
    message = ToolMessage(
        content="Tool output.",
        name=name,
        status=status,
        tool_call_id="search-1",
        artifact=artifact,
    )
    state: AgentState = {"question": "Hello", "messages": [message]}

    with pytest.raises(
        ValueError,
        match="Expected successful search_documents artifacts",
    ):
        collect_results(state)


@pytest.mark.parametrize("has_results", [True, False], ids=["replace", "clear"])
def test_tool_graph_applies_retrieved_update(has_results):
    old = Document(page_content="Old.", metadata={"source": "old.md"})
    new = Document(
        page_content="New.",
        metadata={"source": "new.pdf", "page": 2},
    )
    expected = [(new, 0.2)] if has_results else []
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = expected
    search = create_retriever_tool(store, k=2)

    builder = StateGraph(AgentState)
    builder.add_node("tools", ToolNode([search], handle_tool_errors=False))
    builder.add_node("collect_results", collect_results)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", "collect_results")
    builder.add_edge("collect_results", END)
    graph = builder.compile()

    request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "new topic"},
                "id": "search-1",
                "type": "tool_call",
            }
        ],
    )
    result = graph.invoke(
        {
            "question": "New question",
            "messages": [HumanMessage(content="New question"), request],
            "retrieved": [(old, 0.8)],
        }
    )

    assert result["retrieved"] == expected
    assert result["question"] == "New question"
    assert [message.type for message in result["messages"]] == ["human", "ai", "tool"]
    assert result["messages"][-1].artifact == expected
    assert result["messages"][-1].tool_call_id == "search-1"
    store.similarity_search_with_score.assert_called_once_with("new topic", k=2)


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content="Hello!"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_documents",
                    "args": {"query": "indexing"},
                    "id": "search-1",
                    "type": "tool_call",
                }
            ],
        ),
    ],
    ids=["direct-reply", "tool-request"],
)
def test_decision_node_passes_history_and_returns_only_new_message(response):
    model = Mock(spec=Runnable)
    model.invoke.return_value = response
    decide = create_decision_node(model)

    history = [
        HumanMessage(content="Hello"),
        AIMessage(content="How can I help?"),
        HumanMessage(content="What do my notes say about indexing?"),
    ]
    before = list(history)
    state: AgentState = {
        "question": "What do my notes say about indexing?",
        "messages": history,
    }

    update = decide(state)

    model.invoke.assert_called_once()
    sent = model.invoke.call_args.args[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == DECISION_SYSTEM_PROMPT
    assert sent[1:] == before
    assert update == {"messages": [response]}
    assert state["messages"] == before


@pytest.mark.parametrize(
    ("response", "error_type", "match"),
    [
        (
            HumanMessage(content="Unexpected"),
            TypeError,
            "Expected an AIMessage",
        ),
        (
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "search_documents",
                        "args": "{",
                        "id": "search-1",
                        "error": "Invalid JSON",
                        "type": "invalid_tool_call",
                    }
                ],
            ),
            ValueError,
            "invalid tool calls",
        ),
    ],
    ids=["non-ai-message", "invalid-tool-call"],
)
def test_decision_node_rejects_invalid_responses(response, error_type, match):
    model = Mock(spec=Runnable)
    model.invoke.return_value = response
    decide = create_decision_node(model)
    state: AgentState = {
        "question": "Hello",
        "messages": [HumanMessage(content="Hello")],
    }

    with pytest.raises(error_type, match=match):
        decide(state)

    model.invoke.assert_called_once()


def test_decision_node_propagates_model_errors():
    model = Mock(spec=Runnable)
    model.invoke.side_effect = RuntimeError("Model unavailable")
    decide = create_decision_node(model)
    state: AgentState = {
        "question": "Hello",
        "messages": [HumanMessage(content="Hello")],
    }

    with pytest.raises(RuntimeError, match="Model unavailable"):
        decide(state)

    model.invoke.assert_called_once()


@pytest.mark.parametrize(
    ("verdicts", "expected_indices"),
    [
        ((True, True), [0, 1]),
        ((True, False), [0]),
        ((False, False), []),
    ],
    ids=["all-relevant", "partly-relevant", "none-relevant"],
)
def test_grading_node_preserves_pairs(verdicts, expected_indices):
    first = Document(
        page_content="First.",
        metadata={"source": "first.pdf", "page": 2},
    )
    second = Document(
        page_content="Second.",
        metadata={"source": "second.epub", "section": "chapter.xhtml"},
    )
    pairs = [(first, 0.2), (second, 0.7)]
    before = list(pairs)
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = [
        RelevanceGrade(relevant=value, reason="Example reason.") for value in verdicts
    ]
    node = create_grading_node(grader)
    state: AgentState = {
        "question": "Original question?",
        "query": "rewritten query",
        "messages": [],
        "retrieved": pairs,
    }

    update = node(state)

    assert update == {"retrieved": [before[index] for index in expected_indices]}
    assert state["retrieved"] == before
    assert state["query"] == "rewritten query"
    assert grader.invoke.call_count == 2

    for kept, index in zip(update["retrieved"], expected_indices, strict=True):
        assert kept[0] is before[index][0]

    for call, (chunk, _) in zip(grader.invoke.call_args_list, before, strict=True):
        payload = json.loads(call.args[0][1][1])
        assert payload == {
            "question": "Original question?",
            "passage": chunk.page_content,
        }


def test_grading_node_skips_grader_for_empty_results():
    grader = Mock(spec=Runnable)
    node = create_grading_node(grader)
    state: AgentState = {
        "question": "Question?",
        "messages": [],
        "retrieved": [],
    }

    assert node(state) == {"retrieved": []}
    grader.invoke.assert_not_called()


@pytest.mark.parametrize("completed", [0, 1], ids=["first-call", "second-call"])
def test_grading_node_preserves_input_on_failure(completed):
    pairs = [
        (Document(page_content="One.", metadata={"source": "one.md"}), 0.2),
        (Document(page_content="Two.", metadata={"source": "two.md"}), 0.3),
    ]
    before = list(pairs)
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = [
        RelevanceGrade(relevant=True, reason="Useful evidence.")
    ] * completed + [RuntimeError("Grader unavailable")]
    node = create_grading_node(grader)
    state: AgentState = {
        "question": "Question?",
        "messages": [],
        "retrieved": pairs,
    }

    with pytest.raises(RuntimeError, match="Grader unavailable"):
        node(state)

    assert state["retrieved"] == before
    assert state["messages"] == []
    assert grader.invoke.call_count == completed + 1


@pytest.mark.parametrize("with_old_state", [False, True], ids=["fresh", "stale"])
def test_prepare_turn_resets_search_state_and_preserves_input(with_old_state):
    state: AgentState = {
        "question": "New question",
        "messages": [
            HumanMessage(content="Old question"),
            AIMessage(content="Old answer"),
            HumanMessage(content="New question"),
        ],
        "answer": Answer(text="Old answer", sources=["old.md"]),
    }
    if with_old_state:
        state.update(
            {
                "query": "old query",
                "retrieved": [
                    (
                        Document(
                            page_content="Old.",
                            metadata={"source": "old.md"},
                        ),
                        0.8,
                    )
                ],
                "rewrite_count": 2,
            }
        )
    before = deepcopy(state)

    update = prepare_turn(state)

    assert update == {
        "query": "New question",
        "retrieved": [],
        "rewrite_count": 0,
        "answer": None,
    }
    assert state == before


@pytest.mark.parametrize(
    ("count", "previous_queries"),
    [
        (0, ["file processing"]),
        (1, ["file processing", "unchanged documents"]),
    ],
    ids=["first-rewrite", "second-rewrite"],
)
def test_rewrite_node_builds_request_and_preserves_input(count, previous_queries):
    previous_request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": query},
                "id": f"previous-{index}",
                "type": "tool_call",
            }
            for index, query in enumerate(previous_queries)
        ],
    )
    tool_results = [
        ToolMessage(
            content="No results.",
            name="search_documents",
            tool_call_id=call["id"],
            artifact=[],
        )
        for call in previous_request.tool_calls
    ]
    state: AgentState = {
        "question": "Original question?",
        "query": "stale state query",
        "messages": [
            HumanMessage(content="Original question?"),
            previous_request,
            *tool_results,
        ],
        "retrieved": [],
        "rewrite_count": count,
    }
    before = deepcopy(state)
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = RewrittenQuery(query="new query")

    update = create_rewrite_node(rewriter)(state)

    assert update["query"] == "new query"
    assert update["retrieved"] == []
    assert update["rewrite_count"] == count + 1
    assert len(update["messages"]) == 1
    request = update["messages"][0]
    assert isinstance(request, AIMessage)
    assert len(request.tool_calls) == 1
    call = request.tool_calls[0]
    assert call["name"] == "search_documents"
    assert call["args"] == {"query": "new query"}
    assert call["id"]
    assert call["id"] not in {item["id"] for item in previous_request.tool_calls}
    assert state == before

    rewriter.invoke.assert_called_once()
    payload = json.loads(rewriter.invoke.call_args.args[0][1][1])
    assert payload == {
        "question": "Original question?",
        "previous_queries": previous_queries,
    }


@pytest.mark.parametrize("case", ["no-ai", "latest-direct", "wrong-tool"])
def test_rewrite_node_rejects_invalid_context(case):
    previous_request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": ("other_tool" if case == "wrong-tool" else "search_documents"),
                "args": {"query": "old query"},
                "id": "old-search",
                "type": "tool_call",
            }
        ],
    )
    if case == "no-ai":
        messages = []
    elif case == "latest-direct":
        messages = [previous_request, AIMessage(content="Direct reply")]
    else:
        messages = [previous_request]

    state: AgentState = {
        "question": "Question?",
        "messages": messages,
        "retrieved": [],
        "rewrite_count": 0,
    }
    before = deepcopy(state)
    rewriter = Mock(spec=Runnable)
    node = create_rewrite_node(rewriter)

    with pytest.raises(ValueError, match="Expected"):
        node(state)

    rewriter.invoke.assert_not_called()
    assert state == before


@pytest.mark.parametrize(
    "invalid_query",
    [False, True],
    ids=["request-error", "invalid-query"],
)
def test_rewrite_node_preserves_state_on_failure(invalid_query):
    previous_request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_documents",
                "args": {"query": "old query"},
                "id": "old-search",
                "type": "tool_call",
            }
        ],
    )
    state: AgentState = {
        "question": "Question?",
        "messages": [
            previous_request,
            ToolMessage(
                content="No results.",
                name="search_documents",
                tool_call_id="old-search",
                artifact=[],
            ),
        ],
        "query": "old query",
        "retrieved": [
            (Document(page_content="Old.", metadata={"source": "old.md"}), 0.8)
        ],
        "rewrite_count": 1,
    }
    before = deepcopy(state)
    rewriter = Mock(spec=Runnable)
    if invalid_query:
        rewriter.invoke.return_value = {"query": "   "}
        error_type = ValidationError
    else:
        rewriter.invoke.side_effect = RuntimeError("Rewriter unavailable")
        error_type = RuntimeError
    node = create_rewrite_node(rewriter)

    with pytest.raises(error_type):
        node(state)

    rewriter.invoke.assert_called_once()
    assert state == before


def test_generation_node_uses_only_filtered_passages():
    kept = Document(
        page_content="Kept fact.",
        metadata={"source": "notes.pdf", "page": 2},
    )
    discarded = Document(
        page_content="DISCARDED_MARKER",
        metadata={"source": "discarded.md"},
    )
    state: AgentState = {
        "question": "Original question?",
        "query": "rewritten query",
        "messages": [
            ToolMessage(
                content="DISCARDED_MARKER",
                name="search_documents",
                tool_call_id="search-1",
                artifact=[(discarded, 0.1), (kept, 0.2)],
            )
        ],
        "retrieved": [(kept, 0.2)],
    }
    before = deepcopy(state)
    handler = BaseCallbackHandler()
    handler.on_chat_model_start = Mock()
    llm = FakeListChatModel(
        responses=["Kept fact. [1]"],
        callbacks=[handler],
    )

    update = create_generation_node(llm)(state)

    answer = update["answer"]
    assert isinstance(answer, Answer)
    assert answer.text == "Kept fact. [1]"
    assert answer.sources == ["notes.pdf"]
    assert answer.references == [Citation(source="notes.pdf", page=2)]
    assert len(update["messages"]) == 1
    assert isinstance(update["messages"][0], AIMessage)
    assert update["messages"][0].content == answer.text
    assert state == before

    handler.on_chat_model_start.assert_called_once()
    messages = handler.on_chat_model_start.call_args.args[1][0]
    assert len(messages) == 2
    assert messages[1].content == "Original question?"
    assert "[1] (from notes.pdf, page 2)" in messages[0].content
    assert "Kept fact." in messages[0].content
    assert "DISCARDED_MARKER" not in messages[0].content
    assert "discarded.md" not in messages[0].content


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("没有相关文档怎么办？", "你的文档里没有找到相关内容。"),
        ("What do my documents say?", "I couldn't find this in your documents."),
    ],
)
def test_generation_node_refuses_without_calling_model(question, expected):
    state: AgentState = {
        "question": question,
        "messages": [AIMessage(content="Old answer")],
        "retrieved": [],
        "answer": Answer(text="Old answer", sources=["old.md"]),
    }
    before = deepcopy(state)
    handler = BaseCallbackHandler()
    handler.on_chat_model_start = Mock()
    llm = FakeListChatModel(responses=[], callbacks=[handler])

    update = create_generation_node(llm)(state)

    assert update["answer"] == Answer(text=expected, sources=[])
    assert update["messages"] == [AIMessage(content=expected)]
    handler.on_chat_model_start.assert_not_called()
    assert state == before


def test_generation_node_preserves_state_on_failure(monkeypatch):
    llm = FakeListChatModel(responses=["Unused"])
    invoke = Mock(side_effect=RuntimeError("Generation failed"))
    monkeypatch.setattr(FakeListChatModel, "invoke", invoke)
    state: AgentState = {
        "question": "Question?",
        "messages": [],
        "retrieved": [
            (Document(page_content="Fact.", metadata={"source": "notes.md"}), 0.2)
        ],
        "answer": Answer(text="Old answer", sources=["old.md"]),
    }
    before = deepcopy(state)

    with pytest.raises(RuntimeError, match="Generation failed"):
        create_generation_node(llm)(state)

    invoke.assert_called_once()
    assert state == before
