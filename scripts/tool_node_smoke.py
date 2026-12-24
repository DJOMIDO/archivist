from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from archivist.agent.nodes import collect_results
from archivist.agent.state import AgentState
from archivist.agent.tools import create_retriever_tool

chunk = Document(
    page_content="Unchanged files are skipped during ingestion.",
    metadata={"source": "notes.md", "page": 2},
)
store = Mock(spec=VectorStore)
store.similarity_search_with_score.return_value = [(chunk, 0.2)]
search = create_retriever_tool(store, k=2, max_distance=0.5)

request = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "search_documents",
            "args": {"query": "unchanged files"},
            "id": "search-1",
            "type": "tool_call",
        }
    ],
)

builder = StateGraph(AgentState)
builder.add_node("tools", ToolNode([search], handle_tool_errors=False))
builder.add_node("collect_results", collect_results)
builder.add_edge(START, "tools")
builder.add_edge("tools", "collect_results")
builder.add_edge("collect_results", END)
graph = builder.compile()

result = graph.invoke(
    {
        "question": "How are unchanged files handled?",
        "messages": [request],
    }
)

chunk, distance = result["retrieved"][0]
print(chunk.page_content)
print(chunk.metadata, distance)
print([item.type for item in result["messages"]])
