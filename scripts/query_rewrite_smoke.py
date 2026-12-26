from langchain_core.tracers.langchain import wait_for_all_tracers

from archivist.agent.rewriting import RewrittenQuery, rewrite_query
from archivist.config import Settings
from archivist.qa import get_chat_model

settings = Settings()
llm = get_chat_model(
    settings.chat_model,
    settings.llm_base_url,
    settings.llm_api_key,
    0.0,
    settings.chat_reasoning_effort,
)
rewriter = llm.with_structured_output(
    RewrittenQuery,
    method="json_schema",
    strict=True,
).bind(max_tokens=256)

try:
    result = rewrite_query(
        "How are unchanged files handled during ingestion?",
        ["file processing"],
        rewriter,
    )
    print(result.model_dump_json())
finally:
    wait_for_all_tracers()
