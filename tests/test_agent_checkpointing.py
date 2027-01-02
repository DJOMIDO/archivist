import ast
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore
from langgraph.checkpoint.memory import InMemorySaver

from archivist.agent.checkpointing import (
    create_checkpoint_serializer,
    open_sqlite_checkpointer,
)
from archivist.agent.grading import RelevanceGrade
from archivist.agent.graph import build_agent_graph
from archivist.agent.rewriting import RewrittenQuery
from archivist.agent.state import AgentState
from archivist.agent.tools import create_retriever_tool
from archivist.qa import Answer, Citation


def test_checkpoint_serializer_restores_agent_state():
    state: AgentState = {
        "question": "原始问题？",
        "query": "rewritten query",
        "rewrite_count": 1,
        "messages": [
            HumanMessage(content="原始问题？", id="human-1"),
            AIMessage(content="A fact. [1]", id="ai-1"),
        ],
        "retrieved": [
            (
                Document(
                    page_content="A fact.",
                    metadata={"source": "notes.pdf", "page": 2},
                ),
                0.2,
            )
        ],
        "answer": Answer(
            text="A fact. [1]",
            sources=["notes.pdf"],
            references=[Citation(source="notes.pdf", page=2)],
        ),
    }
    serializer = create_checkpoint_serializer()

    restored = serializer.loads_typed(serializer.dumps_typed(state))

    assert restored["question"] == state["question"]
    assert restored["query"] == state["query"]
    assert restored["rewrite_count"] == 1
    assert restored["messages"] == state["messages"]
    assert isinstance(restored["messages"][0], HumanMessage)
    assert isinstance(restored["messages"][1], AIMessage)

    chunk, distance = restored["retrieved"][0]
    assert isinstance(chunk, Document)
    assert chunk == state["retrieved"][0][0]
    assert distance == 0.2

    assert isinstance(restored["answer"], Answer)
    assert restored["answer"] == state["answer"]
    assert isinstance(restored["answer"].references[0], Citation)


def test_checkpoint_restores_history_and_resets_turn_state():
    chunk = Document(
        page_content="A fact.",
        metadata={"source": "notes.pdf", "page": 2},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.side_effect = [
        [],
        [(chunk, 0.2)],
    ]
    model = Mock(spec=Runnable)
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_documents",
                    "args": {"query": "initial"},
                    "id": "search-1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="Hello again!"),
    ]
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=True,
        reason="Useful.",
    )
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = RewrittenQuery(query="retry query")
    graph = build_agent_graph(
        model,
        create_retriever_tool(store, k=2),
        grader,
        rewriter,
        FakeListChatModel(responses=["A fact. [1]"]),
        max_rewrites=1,
        checkpointer=InMemorySaver(serde=create_checkpoint_serializer()),
    )
    config = {"configurable": {"thread_id": "session-a"}}

    first = graph.invoke(
        {
            "question": "First question?",
            "messages": [HumanMessage(content="First question?")],
        },
        config=config,
    )
    saved = graph.get_state(config).values
    assert saved["answer"] == first["answer"]
    assert saved["rewrite_count"] == 1
    assert len(saved["retrieved"]) == 1
    history = saved["messages"]

    second = graph.invoke(
        {
            "question": "Hello again!",
            "messages": [HumanMessage(content="Hello again!")],
        },
        config=config,
    )

    sent = model.invoke.call_args.args[0]
    assert sent[1:-1] == history
    assert sent[-1].content == "Hello again!"
    assert second["messages"][:-2] == history
    assert len(second["messages"]) == len(history) + 2
    assert second["query"] == "Hello again!"
    assert second["retrieved"] == []
    assert second["answer"] is None
    assert second["rewrite_count"] == 0
    assert model.invoke.call_count == 2
    rewriter.invoke.assert_called_once()
    assert store.similarity_search_with_score.call_count == 2
    grader.invoke.assert_called_once()


def test_checkpoint_isolates_threads():
    handler = BaseCallbackHandler()
    handler.on_chat_model_start = Mock()
    decision = FakeListChatModel(
        responses=["Acknowledged."],
        callbacks=[handler],
    )
    store = Mock(spec=VectorStore)
    grader = Mock(spec=Runnable)
    rewriter = Mock(spec=Runnable)
    graph = build_agent_graph(
        decision,
        create_retriever_tool(store, k=2),
        grader,
        rewriter,
        FakeListChatModel(responses=[]),
        max_rewrites=0,
        checkpointer=InMemorySaver(serde=create_checkpoint_serializer()),
    )

    for thread_id, text, expected in (
        ("session-a", "First message", 2),
        ("session-a", "Second message", 4),
        ("session-b", "Other message", 2),
    ):
        result = graph.invoke(
            {
                "question": text,
                "messages": [HumanMessage(content=text)],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        assert len(result["messages"]) == expected

    last_input = handler.on_chat_model_start.call_args.args[1][0]
    assert len(last_input) == 2
    assert last_input[-1].content == "Other message"

    saved_a = graph.get_state({"configurable": {"thread_id": "session-a"}}).values
    assert [message.content for message in saved_a["messages"]] == [
        "First message",
        "Acknowledged.",
        "Second message",
        "Acknowledged.",
    ]
    assert handler.on_chat_model_start.call_count == 3
    store.similarity_search_with_score.assert_not_called()
    grader.invoke.assert_not_called()
    rewriter.invoke.assert_not_called()


def test_sqlite_checkpointer_creates_parent_and_closes_connection(tmp_path):
    path = tmp_path / "nested" / "checkpoints.sqlite"

    with open_sqlite_checkpointer(path) as saver:
        assert path.is_file()
        assert saver.conn.execute("SELECT 1").fetchone() == (1,)

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        saver.conn.execute("SELECT 1")


def test_sqlite_checkpointer_closes_connection_after_failure(tmp_path):
    path = tmp_path / "checkpoints.sqlite"

    with (
        pytest.raises(RuntimeError, match="Example failure"),
        open_sqlite_checkpointer(path) as saver,
    ):
        raise RuntimeError("Example failure")

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        saver.conn.execute("SELECT 1")


def test_sqlite_checkpoint_restores_rag_state_and_continues(tmp_path):
    chunk = Document(
        page_content="A fact.",
        metadata={"source": "notes.pdf", "page": 2},
    )
    store = Mock(spec=VectorStore)
    store.similarity_search_with_score.return_value = [(chunk, 0.2)]
    search = create_retriever_tool(store, k=2)
    model = Mock(spec=Runnable)
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_documents",
                    "args": {"query": "lookup"},
                    "id": "search-1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="Hello again!"),
    ]
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = RelevanceGrade(
        relevant=True,
        reason="Useful.",
    )
    rewriter = Mock(spec=Runnable)
    answer_model = FakeListChatModel(responses=["A fact. [1]"])

    def build(saver):
        return build_agent_graph(
            model,
            search,
            grader,
            rewriter,
            answer_model,
            max_rewrites=0,
            checkpointer=saver,
        )

    path = tmp_path / "checkpoints.sqlite"
    config = {"configurable": {"thread_id": "session-a"}}

    with open_sqlite_checkpointer(path) as saver:
        graph = build(saver)
        first = graph.invoke(
            {
                "question": "First question?",
                "messages": [HumanMessage(content="First question?")],
            },
            config=config,
        )

    with open_sqlite_checkpointer(path) as saver:
        graph = build(saver)
        saved = graph.get_state(config).values
        assert isinstance(saved["answer"], Answer)
        assert saved["answer"] == first["answer"]
        assert saved["answer"].references == [Citation(source="notes.pdf", page=2)]
        restored_chunk, distance = saved["retrieved"][0]
        assert isinstance(restored_chunk, Document)
        assert restored_chunk == chunk
        assert distance == 0.2
        history = saved["messages"]

        second = graph.invoke(
            {
                "question": "Hello again!",
                "messages": [HumanMessage(content="Hello again!")],
            },
            config=config,
        )

    assert model.invoke.call_args.args[0][1:-1] == history
    assert second["messages"][:-2] == history
    assert second["query"] == "Hello again!"
    assert second["retrieved"] == []
    assert second["answer"] is None
    assert second["rewrite_count"] == 0
    assert model.invoke.call_count == 2
    store.similarity_search_with_score.assert_called_once_with("lookup", k=2)
    grader.invoke.assert_called_once()
    rewriter.invoke.assert_not_called()


def test_sqlite_checkpoint_persists_across_processes(tmp_path):
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "checkpoint_process_smoke.py"
    )
    database = tmp_path / "checkpoints.sqlite"
    cases = [
        ("First message", "session-a", ["First message"]),
        (
            "Second message",
            "session-a",
            ["First message", "Second message"],
        ),
        ("Other message", "session-b", ["Other message"]),
    ]

    for message, thread_id, expected in cases:
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                str(database),
                message,
                "--thread-id",
                thread_id,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert ast.literal_eval(result.stdout.strip()) == expected
