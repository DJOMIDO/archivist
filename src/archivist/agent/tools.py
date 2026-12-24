"""Tools for searching indexed documents."""

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import VectorStore

from archivist.qa import format_context
from archivist.retrieval import retrieve


def create_retriever_tool(
    vector_store: VectorStore,
    k: int,
    max_distance: float | None = None,
) -> BaseTool:
    """Build a search tool with explicitly supplied retrieval dependencies."""

    @tool(response_format="content_and_artifact")
    def search_documents(query: str) -> tuple[str, list[tuple[Document, float]]]:
        """Search imported documents for passages relevant to a query."""
        results = retrieve(vector_store, query, k, max_distance)
        content = format_context([doc for doc, _ in results])
        return content or "No relevant passages found.", results

    return search_documents
