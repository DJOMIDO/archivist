"""Shared state schema for the RAG agent."""

from typing import NotRequired

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Track conversation messages, the original question, and retrieval query."""

    question: str
    query: NotRequired[str]
