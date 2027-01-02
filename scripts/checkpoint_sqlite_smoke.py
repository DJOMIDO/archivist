from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from archivist.agent.checkpointing import open_sqlite_checkpointer


def keep_state(state: MessagesState) -> dict[str, object]:
    return {}


builder = StateGraph(MessagesState)
builder.add_node("keep_state", keep_state)
builder.add_edge(START, "keep_state")
builder.add_edge("keep_state", END)
config = {"configurable": {"thread_id": "session-a"}}

with TemporaryDirectory() as directory:
    path = Path(directory) / "nested" / "checkpoints.sqlite"
    for text in ("First message", "Second message"):
        with open_sqlite_checkpointer(path) as saver:
            graph = builder.compile(checkpointer=saver)
            result = graph.invoke(
                {"messages": [HumanMessage(content=text)]},
                config=config,
            )
            print([message.content for message in result["messages"]])
