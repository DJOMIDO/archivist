import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from archivist.agent.state import AgentState


def test_agent_state_appends_messages_and_preserves_fields():
    def reply(state: AgentState) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="Ready.", id="reply-1")]}

    builder = StateGraph(AgentState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    graph = builder.compile()

    result = graph.invoke(
        {
            "question": "  Hello  ",
            "query": "Hello",
            "messages": [HumanMessage(content="  Hello  ", id="user-1")],
        }
    )

    assert result["question"] == "  Hello  "
    assert result["query"] == "Hello"
    assert [(message.id, message.content) for message in result["messages"]] == [
        ("user-1", "  Hello  "),
        ("reply-1", "Ready."),
    ]


def test_agent_state_updates_message_with_same_id():
    def revise(state: AgentState) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="Revised reply.", id="reply-1")]}

    builder = StateGraph(AgentState)
    builder.add_node("revise", revise)
    builder.add_edge(START, "revise")
    builder.add_edge("revise", END)
    graph = builder.compile()

    result = graph.invoke(
        {
            "question": "Hello",
            "messages": [
                HumanMessage(content="Hello", id="user-1"),
                AIMessage(content="Original reply.", id="reply-1"),
            ],
        }
    )

    assert [(message.id, message.content) for message in result["messages"]] == [
        ("user-1", "Hello"),
        ("reply-1", "Revised reply."),
    ]


@pytest.mark.parametrize("has_results", [True, False], ids=["replace", "clear"])
def test_agent_state_replaces_retrieved_results(has_results):
    old_chunk = Document(page_content="Old passage.", metadata={"source": "old.md"})
    new_chunk = Document(
        page_content="New passage.",
        metadata={"source": "new.pdf", "page": 2},
    )
    expected = [(new_chunk, 0.1)] if has_results else []

    def retrieve_stub(state: AgentState) -> dict[str, list[tuple[Document, float]]]:
        return {"retrieved": expected}

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_stub)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", END)
    graph = builder.compile()

    result = graph.invoke(
        {
            "question": "What changed?",
            "query": "changed",
            "messages": [],
            "retrieved": [(old_chunk, 0.8)],
        }
    )

    assert result["retrieved"] == expected
    assert result["question"] == "What changed?"
    assert result["query"] == "changed"
