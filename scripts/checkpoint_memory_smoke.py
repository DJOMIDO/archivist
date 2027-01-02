from unittest.mock import Mock

from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore
from langgraph.checkpoint.memory import InMemorySaver

from archivist.agent.checkpointing import create_checkpoint_serializer
from archivist.agent.graph import build_agent_graph
from archivist.agent.tools import create_retriever_tool

store = Mock(spec=VectorStore)
search = create_retriever_tool(store, k=2)
decision = FakeListChatModel(responses=["Acknowledged."])
grader = Mock(spec=Runnable)
rewriter = Mock(spec=Runnable)
answer_model = FakeListChatModel(responses=[])

graph = build_agent_graph(
    decision,
    search,
    grader,
    rewriter,
    answer_model,
    max_rewrites=0,
    checkpointer=InMemorySaver(serde=create_checkpoint_serializer()),
)

for thread_id, text in (
    ("session-a", "First message"),
    ("session-a", "Second message"),
    ("session-b", "Other message"),
):
    result = graph.invoke(
        {
            "question": text,
            "messages": [HumanMessage(content=text)],
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    print(thread_id, len(result["messages"]))

store.similarity_search_with_score.assert_not_called()
grader.invoke.assert_not_called()
rewriter.invoke.assert_not_called()
