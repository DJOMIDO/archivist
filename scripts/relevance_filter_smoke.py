from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from archivist.agent.grading import RelevanceGrade
from archivist.agent.nodes import create_grading_node

question = "How are unchanged files handled?"
retrieved = [
    (
        Document(
            page_content="Unchanged files are skipped.",
            metadata={"source": "notes.pdf", "page": 2},
        ),
        0.2,
    ),
    (
        Document(
            page_content="HTML cleanup removes scripts.",
            metadata={"source": "html.md"},
        ),
        0.7,
    ),
]
grader = Mock(spec=Runnable)
grader.invoke.side_effect = [
    RelevanceGrade(relevant=True, reason="Useful evidence."),
    RelevanceGrade(relevant=False, reason="Different topic."),
]

grade_documents = create_grading_node(grader)
update = grade_documents(
    {
        "question": question,
        "messages": [],
        "retrieved": retrieved,
    }
)
kept = update["retrieved"]

print("Original:", len(retrieved))
print("Kept:", len(kept))
for chunk, distance in kept:
    print(chunk.metadata, distance)
