from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from archivist.agent.tools import create_retriever_tool

chunk = Document(
    page_content="Unchanged files are skipped during ingestion.",
    metadata={"source": "notes.md", "page": 2},
)
store = Mock(spec=VectorStore)
store.similarity_search_with_score.return_value = [(chunk, 0.2)]

search_documents = create_retriever_tool(store, k=2, max_distance=0.5)
query = "How are unchanged files handled?"

message = search_documents.invoke(
    {
        "name": "search_documents",
        "args": {"query": query},
        "id": "search-1",
        "type": "tool_call",
    }
)

store.similarity_search_with_score.assert_called_once_with(query, k=2)

print(message.content)
chunk, distance = message.artifact[0]
print(chunk.metadata, distance)
print(message.tool_call_id)
