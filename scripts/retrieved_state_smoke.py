from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from archivist.agent.state import AgentState


def clear_results(
    state: AgentState,
) -> dict[str, list[tuple[Document, float]]]:
    return {"retrieved": []}


builder = StateGraph(AgentState)
builder.add_node("clear_results", clear_results)
builder.add_edge(START, "clear_results")
builder.add_edge("clear_results", END)
graph = builder.compile()

chunk = Document(
    page_content="Example passage.",
    metadata={"source": "notes.md"},
)
result = graph.invoke(
    {
        "question": "What do my notes say?",
        "messages": [],
        "retrieved": [(chunk, 0.2)],
    }
)
print(result["retrieved"])
