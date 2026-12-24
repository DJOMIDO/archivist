"""State-update nodes for the RAG agent."""

from langchain_core.documents import Document
from langchain_core.messages import ToolMessage

from archivist.agent.state import AgentState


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
