import json
from unittest.mock import Mock

import pytest
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from archivist.agent.rewriting import (
    REWRITE_PROMPT,
    RewrittenQuery,
    rewrite_query,
)


@pytest.mark.parametrize(
    "response",
    [
        RewrittenQuery(query="new query"),
        {"query": "  new query  "},
    ],
    ids=["typed-output", "normalize-spaces"],
)
def test_rewrite_query_preserves_input_and_validates_output(response):
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = response
    previous_queries = ["file processing", "unchanged documents"]
    before = list(previous_queries)
    question = "未变化的文件如何处理？"

    result = rewrite_query(question, previous_queries, rewriter)

    assert result == RewrittenQuery(query="new query")
    assert previous_queries == before
    rewriter.invoke.assert_called_once()
    messages = rewriter.invoke.call_args.args[0]
    assert len(messages) == 2
    assert messages[0] == ("system", REWRITE_PROMPT)
    assert messages[1][0] == "human"
    assert json.loads(messages[1][1]) == {
        "question": question,
        "previous_queries": before,
    }


@pytest.mark.parametrize(
    "response",
    [
        {"query": ""},
        {"query": "   "},
        {"query": 123},
        {},
        {"query": "valid", "extra": 1},
    ],
    ids=["empty", "blank", "wrong-type", "missing-query", "extra-field"],
)
def test_rewrite_query_rejects_invalid_outputs(response):
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.return_value = response

    with pytest.raises(ValidationError):
        rewrite_query("Question?", ["old query"], rewriter)

    rewriter.invoke.assert_called_once()


def test_rewrite_query_propagates_request_errors():
    rewriter = Mock(spec=Runnable)
    rewriter.invoke.side_effect = RuntimeError("Rewriter unavailable")

    with pytest.raises(RuntimeError, match="Rewriter unavailable"):
        rewrite_query("Question?", ["old query"], rewriter)

    rewriter.invoke.assert_called_once()
