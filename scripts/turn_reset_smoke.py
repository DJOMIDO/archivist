from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from archivist.agent.nodes import prepare_turn
from archivist.agent.state import AgentState

state: AgentState = {
    "question": "New question",
    "messages": [HumanMessage(content="New question")],
    "query": "old query",
    "retrieved": [
        (
            Document(page_content="Old.", metadata={"source": "old.md"}),
            0.8,
        )
    ],
    "rewrite_count": 2,
}

update = prepare_turn(state)

print(update)
print("Input count:", state["rewrite_count"])
