from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    rewrite_count: int
    max_rewrites: int


def rewrite(state: State) -> dict[str, int]:
    return {"rewrite_count": state["rewrite_count"] + 1}


def route(state: State) -> str:
    if state["rewrite_count"] < state["max_rewrites"]:
        return "rewrite"
    return END


builder = StateGraph(State)
builder.add_node("rewrite", rewrite)
destinations = {"rewrite": "rewrite", "__end__": END}
builder.add_conditional_edges(START, route, destinations)
builder.add_conditional_edges("rewrite", route, destinations)
graph = builder.compile()

for limit in (0, 2):
    result = graph.invoke({"rewrite_count": 0, "max_rewrites": limit})
    print("Limit:", limit, "Rewrites:", result["rewrite_count"])
