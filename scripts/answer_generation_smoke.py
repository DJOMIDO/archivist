from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from archivist.agent.nodes import create_generation_node

question = "How are unchanged files handled?"
filtered = [
    (
        Document(
            page_content="Unchanged files are skipped.",
            metadata={"source": "notes.pdf", "page": 2},
        ),
        0.2,
    )
]
llm = FakeListChatModel(
    responses=["Unchanged files are skipped. [1]"],
)
generate = create_generation_node(llm)

update = generate(
    {
        "question": question,
        "messages": [],
        "retrieved": filtered,
    }
)
answer = update["answer"]
print(answer.text)
print(answer.references)

missing = generate(
    {
        "question": question,
        "messages": [],
        "retrieved": [],
    }
)["answer"]
print(missing.text)
print(missing.references)
