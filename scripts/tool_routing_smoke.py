from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_core.vectorstores import VectorStore

from archivist.agent.grading import RelevanceGrade
from archivist.agent.graph import build_agent_graph
from archivist.agent.rewriting import RewrittenQuery
from archivist.agent.tools import create_retriever_tool
from archivist.config import Settings
from archivist.qa import get_chat_model

settings = Settings()
store = Mock(spec=VectorStore)
chunk = Document(
    page_content="Unchanged files are skipped during ingestion.",
    metadata={"source": "notes.md"},
)
store.similarity_search_with_score.side_effect = [
    [],
    [(chunk, 0.2)],
]
search = create_retriever_tool(store, k=settings.retrieval_top_k)

llm = get_chat_model(
    settings.chat_model,
    settings.llm_base_url,
    settings.llm_api_key,
    0.0,
    settings.chat_reasoning_effort,
)
model = llm.bind_tools([search], tool_choice="auto").bind(max_tokens=256)

grader = llm.with_structured_output(
    RelevanceGrade,
    method="json_schema",
    strict=True,
).bind(max_tokens=256)
rewriter = llm.with_structured_output(
    RewrittenQuery,
    method="json_schema",
    strict=True,
).bind(max_tokens=256)
graph = build_agent_graph(
    model,
    search,
    grader,
    rewriter,
    llm,
    max_rewrites=settings.agent_max_rewrites,
)

try:
    for question in (
        "Hello!",
        "According to my documents, how are unchanged files handled during ingestion?",
    ):
        result = graph.invoke(
            {
                "question": question,
                "messages": [HumanMessage(content=question)],
                "retrieved": [],
            }
        )
        print("Question:", question)
        print("Messages:", [message.type for message in result["messages"]])
        print("Retrieved:", len(result["retrieved"]))
        print("Last message:", result["messages"][-1].content)
        print("Rewrites:", result["rewrite_count"])
        answer = result["answer"]
        print("References:", answer.references if answer is not None else [])
finally:
    wait_for_all_tracers()
