from langchain_core.tracers.langchain import wait_for_all_tracers

from archivist.agent.grading import RelevanceGrade, grade_relevance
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
grader = llm.with_structured_output(
    RelevanceGrade,
    method="json_schema",
    strict=True,
).bind(max_tokens=256)

question = "How are unchanged files handled during ingestion?"

try:
    for passage in (
        "Files with unchanged content and a consistent index are skipped "
        "without parsing or embedding.",
        "HTML imports remove scripts and navigation elements.",
    ):
        grade = grade_relevance(question, passage, grader)
        print("Passage:", passage)
        print(grade.model_dump_json())
finally:
    wait_for_all_tracers()
