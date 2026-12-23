from langgraph.graph import END, START, StateGraph

from archivist.agent.state import AgentState


def normalize(state: AgentState) -> dict[str, str]:
    return {"query": state["question"].strip()}


builder = StateGraph(AgentState)
builder.add_node("normalize", normalize)
builder.add_edge(START, "normalize")
builder.add_edge("normalize", END)
graph = builder.compile()

print(graph.invoke({"question": "  How does indexing work?  ", "messages": []}))
