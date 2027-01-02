import argparse
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from archivist.agent.checkpointing import open_sqlite_checkpointer


def keep_state(state: MessagesState) -> dict[str, object]:
    return {}


parser = argparse.ArgumentParser()
parser.add_argument("database", type=Path)
parser.add_argument("message")
parser.add_argument("--thread-id", default="session-a")
args = parser.parse_args()

builder = StateGraph(MessagesState)
builder.add_node("keep_state", keep_state)
builder.add_edge(START, "keep_state")
builder.add_edge("keep_state", END)

with open_sqlite_checkpointer(args.database) as saver:
    graph = builder.compile(checkpointer=saver)
    result = graph.invoke(
        {"messages": [HumanMessage(content=args.message)]},
        config={"configurable": {"thread_id": args.thread_id}},
    )
    print([message.content for message in result["messages"]])
