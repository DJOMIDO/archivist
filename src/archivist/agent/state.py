"""Shared state schema for the RAG agent."""

from typing import NotRequired

from langchain_core.documents import Document
from langgraph.graph import MessagesState

from archivist.qa import Answer


class AgentState(MessagesState):
    """Track messages, the original question, query, and retrieved passages."""

    question: str
    query: NotRequired[str]
    retrieved: NotRequired[list[tuple[Document, float]]]
    rewrite_count: NotRequired[int]
    answer: NotRequired[Answer | None]
