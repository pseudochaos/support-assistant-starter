"""FakeModel as the judge of create_llm_as_judge from openevals. Course file: do not edit.

The judge's model gets scripted replies like any FakeModel: a dict with
"reasoning" and "score" is a verdict, InvalidOutput is output that does not
parse, an exception is a provider error. create_llm_as_judge does not turn a
failure into a verdict: it raises, so "not evaluated" is your harness's job.
"""

import pytest
from fakes import FakeModel, InvalidOutput
from langchain_core.exceptions import OutputParserException
from openevals.llm import create_llm_as_judge

PROMPT = "Does the answer say only what the fragments say?\n\n{context}\n\n{outputs}"


def judge_with(*replies):
    return create_llm_as_judge(prompt=PROMPT, judge=FakeModel(replies=list(replies)), feedback_key="faithfulness")


def test_scripted_verdict_comes_back_as_score_and_comment():
    judge = judge_with({"reasoning": "The answer adds a phone number.", "score": False})

    result = judge(context="Fragment", outputs="Answer")

    assert result["key"] == "faithfulness"
    assert result["score"] is False
    assert result["comment"] == "The answer adds a phone number."


def test_unparsed_verdict_raises_instead_of_passing():
    judge = judge_with(InvalidOutput("not json"))

    with pytest.raises(OutputParserException):
        judge(context="Fragment", outputs="Answer")


def test_provider_error_raises():
    judge = judge_with(TimeoutError("timed out"))

    with pytest.raises(TimeoutError):
        judge(context="Fragment", outputs="Answer")
