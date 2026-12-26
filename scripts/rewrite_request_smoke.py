from unittest.mock import Mock
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from archivist.agent.nodes import create_rewrite_node
from archivist.agent.rewriting import RewrittenQuery

question = "How are unchanged files handled?"
rewrite_count = 0

rewriter = Mock(spec=Runnable)
rewriter.invoke.return_value = RewrittenQuery(query="unchanged files ingestion")
rewrite = create_rewrite_node(rewriter)

request = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "search_documents",
            "args": {"query": "file processing"},
            "id": uuid4().hex,
            "type": "tool_call",
        }
    ],
)
update = rewrite(
    {
        "question": question,
        "messages": [request],
        "retrieved": [],
        "rewrite_count": rewrite_count,
    }
)
request = update["messages"][0]

print(request.tool_calls[0]["name"])
print(request.tool_calls[0]["args"])
print("Next count:", update["rewrite_count"])
