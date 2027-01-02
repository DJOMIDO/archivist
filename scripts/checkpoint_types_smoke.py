from archivist.agent.checkpointing import create_checkpoint_serializer
from archivist.qa import Answer, Citation

serializer = create_checkpoint_serializer()
original = Answer(
    text="A fact. [1]",
    sources=["notes.pdf"],
    references=[Citation(source="notes.pdf", page=2)],
)
saved = serializer.dumps_typed(original)
restored = serializer.loads_typed(saved)

print(type(restored).__name__, restored == original)
print(type(restored.references[0]).__name__)
