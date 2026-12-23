from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from archivist.agent.state import AgentState


def reply(state: AgentState) -> dict[str, list[AIMessage]]:
    return {"messages": [AIMessage(content="Ready to search your documents.")]}


builder = StateGraph(AgentState)
builder.add_node("reply", reply)
builder.add_edge(START, "reply")
builder.add_edge("reply", END)
graph = builder.compile()

result = graph.invoke(
    {
        "question": "Hello",
        "messages": [HumanMessage(content="Hello")],
    }
)

print("question:", result["question"])
for message in result["messages"]:
    print(message.type, message.content)
