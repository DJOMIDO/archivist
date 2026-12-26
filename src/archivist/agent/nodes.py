"""State-update nodes for the RAG agent."""

from collections.abc import Callable
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from archivist.agent.grading import grade_relevance
from archivist.agent.rewriting import rewrite_query
from archivist.agent.state import AgentState
from archivist.qa import answer_question

DECISION_SYSTEM_PROMPT = (
    "You are Archivist, a document assistant. For questions about the user's "
    "documents, call search_documents before answering. For greetings, reply "
    "briefly without tools. Do not invent document contents."
)


def create_decision_node(
    model: Runnable,
) -> Callable[[AgentState], dict[str, list[AIMessage]]]:
    """Build a decision node from a model with tools already bound."""

    def decide(state: AgentState) -> dict[str, list[AIMessage]]:
        response = model.invoke(
            [SystemMessage(content=DECISION_SYSTEM_PROMPT), *state["messages"]]
        )
        if not isinstance(response, AIMessage):
            raise TypeError("Expected an AIMessage from the decision model")
        if response.invalid_tool_calls:
            raise ValueError("Decision model returned invalid tool calls")
        return {"messages": [response]}

    return decide


def collect_results(state: AgentState) -> dict[str, list[tuple[Document, float]]]:
    """Collect the latest batch of successful search artifacts in message order."""
    tool_messages: list[ToolMessage] = []
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            break
        tool_messages.append(message)

    if not tool_messages:
        raise ValueError("Expected search_documents tool results")

    retrieved: list[tuple[Document, float]] = []
    for message in reversed(tool_messages):
        if (
            message.name != "search_documents"
            or message.status != "success"
            or not isinstance(message.artifact, list)
        ):
            raise ValueError("Expected successful search_documents artifacts")
        retrieved.extend(message.artifact)

    return {"retrieved": retrieved}


def create_grading_node(
    grader: Runnable,
) -> Callable[[AgentState], dict[str, list[tuple[Document, float]]]]:
    """Build a node that keeps only passages judged relevant to the question."""

    def grade_documents(state: AgentState) -> dict[str, list[tuple[Document, float]]]:
        kept: list[tuple[Document, float]] = []
        for chunk, distance in state["retrieved"]:
            grade = grade_relevance(state["question"], chunk.page_content, grader)
            if grade.relevant:
                kept.append((chunk, distance))
        return {"retrieved": kept}

    return grade_documents


def prepare_turn(state: AgentState) -> dict[str, object]:
    """Reset per-turn RAG state while preserving conversation history."""
    return {
        "query": state["question"],
        "retrieved": [],
        "rewrite_count": 0,
        "answer": None,
    }


def create_rewrite_node(
    rewriter: Runnable,
) -> Callable[[AgentState], dict[str, object]]:
    """Build a node that rewrites the latest search batch and schedules a retry."""

    def rewrite(state: AgentState) -> dict[str, object]:
        previous_request = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, AIMessage)
            ),
            None,
        )
        if previous_request is None or not previous_request.tool_calls:
            raise ValueError("Expected a previous search tool call")
        if any(
            call["name"] != "search_documents" for call in previous_request.tool_calls
        ):
            raise ValueError("Expected only search_documents tool calls")

        previous_queries = [
            call["args"]["query"] for call in previous_request.tool_calls
        ]
        result = rewrite_query(state["question"], previous_queries, rewriter)
        request = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_documents",
                    "args": {"query": result.query},
                    "id": uuid4().hex,
                    "type": "tool_call",
                }
            ],
        )
        return {
            "query": result.query,
            "retrieved": [],
            "rewrite_count": state["rewrite_count"] + 1,
            "messages": [request],
        }

    return rewrite


def create_generation_node(
    llm: BaseChatModel,
) -> Callable[[AgentState], dict[str, object]]:
    """Build a node that answers from filtered passages and records citations."""

    def generate(state: AgentState) -> dict[str, object]:
        chunks = [chunk for chunk, _ in state["retrieved"]]
        answer = answer_question(state["question"], chunks, llm)
        return {
            "answer": answer,
            "messages": [AIMessage(content=answer.text)],
        }

    return generate
