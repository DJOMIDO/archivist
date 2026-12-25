import json
from unittest.mock import Mock

import pytest
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from archivist.agent.grading import (
    RELEVANCE_PROMPT,
    RelevanceGrade,
    grade_relevance,
)


@pytest.mark.parametrize("relevant", [True, False])
def test_grade_relevance_preserves_verdict_and_sends_payload(relevant):
    expected = RelevanceGrade(relevant=relevant, reason="Example reason.")
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = expected
    question = "未变化的文件如何处理？"
    passage = "Example passage."

    result = grade_relevance(question, passage, grader)

    assert result == expected
    grader.invoke.assert_called_once()
    messages = grader.invoke.call_args.args[0]
    assert len(messages) == 2
    assert messages[0] == ("system", RELEVANCE_PROMPT)
    assert messages[1][0] == "human"
    assert json.loads(messages[1][1]) == {
        "question": question,
        "passage": passage,
    }


@pytest.mark.parametrize(
    "response",
    [
        {"relevant": "true", "reason": "Text."},
        {"relevant": True, "reason": ""},
        {"relevant": True},
        {"relevant": True, "reason": "Text.", "extra": 1},
    ],
    ids=["string-bool", "empty-reason", "missing-reason", "extra-field"],
)
def test_grade_relevance_rejects_invalid_outputs(response):
    grader = Mock(spec=Runnable)
    grader.invoke.return_value = response

    with pytest.raises(ValidationError):
        grade_relevance("Question?", "Passage.", grader)

    grader.invoke.assert_called_once()


def test_grade_relevance_propagates_grader_errors():
    grader = Mock(spec=Runnable)
    grader.invoke.side_effect = RuntimeError("Grader unavailable")

    with pytest.raises(RuntimeError, match="Grader unavailable"):
        grade_relevance("Question?", "Passage.", grader)

    grader.invoke.assert_called_once()
