from unittest.mock import Mock

from langchain_core.messages import HumanMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_core.vectorstores import VectorStore

from archivist.agent.nodes import create_decision_node
from archivist.agent.tools import create_retriever_tool
from archivist.config import Settings
from archivist.qa import get_chat_model

settings = Settings()
store = Mock(spec=VectorStore)
search = create_retriever_tool(store, k=settings.retrieval_top_k)

llm = get_chat_model(
    settings.chat_model,
    settings.llm_base_url,
    settings.llm_api_key,
    0.0,
    settings.chat_reasoning_effort,
)
model = llm.bind_tools([search], tool_choice="auto").bind(max_tokens=256)
decide = create_decision_node(model)

try:
    for question in (
        "Hello!",
        "According to my documents, how are unchanged files handled during ingestion?",
    ):
        update = decide(
            {
                "question": question,
                "messages": [HumanMessage(content=question)],
            }
        )
        response = update["messages"][0]
        print("Question:", question)
        print("Content:", response.content)
        print("Tool calls:", response.tool_calls)

    store.similarity_search_with_score.assert_not_called()
finally:
    wait_for_all_tracers()
