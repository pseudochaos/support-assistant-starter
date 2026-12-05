"""FakeModel as a failing and a slow provider. Course file: do not edit.

A provider failure is a scripted exception of the type the real model raises;
a slow reply is Slow(seconds, reply). The last test shows LangChain's
ModelFallbackMiddleware on two fakes: the fallback answers after the primary
fails, and when both fail the error reaches the code that called the agent,
so the handover to an operator stays your code's last step.
"""

import time

import pytest
from fakes import FakeModel, Slow
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_core.exceptions import ModelAPIError, ModelRateLimitError
from langchain_core.messages import HumanMessage


def ask(model, text="Як скинути пароль?"):
    return model.invoke([HumanMessage(text)]).text


def test_provider_error_is_raised_as_scripted():
    model = FakeModel(replies=[ModelRateLimitError("429 quota exhausted")])

    with pytest.raises(ModelRateLimitError):
        ask(model)


def test_slow_reply_comes_after_the_delay():
    model = FakeModel(replies=[Slow(0.2, "Відповідь")])

    started = time.perf_counter()
    answer = ask(model)

    assert answer == "Відповідь"
    assert time.perf_counter() - started >= 0.2


def test_slow_failure_raises_after_the_delay():
    model = FakeModel(replies=[Slow(0.1, ModelAPIError("503 overloaded"))])

    with pytest.raises(ModelAPIError):
        ask(model)


def agent_with(primary, fallback):
    return create_agent(primary, tools=[], middleware=[ModelFallbackMiddleware(fallback)])


def test_fallback_model_answers_when_the_primary_fails():
    primary = FakeModel(replies=[ModelAPIError("503 overloaded")])
    fallback = FakeModel(replies=["Відповідь резервної моделі"])

    result = agent_with(primary, fallback).invoke({"messages": [HumanMessage("Як скинути пароль?")]})

    assert result["messages"][-1].text == "Відповідь резервної моделі"
    assert len(primary.received) == 1 and len(fallback.received) == 1


def test_when_both_models_fail_the_error_reaches_the_caller():
    primary = FakeModel(replies=[ModelAPIError("503 overloaded")])
    fallback = FakeModel(replies=[ModelRateLimitError("429 quota exhausted")])

    with pytest.raises(ModelRateLimitError):
        agent_with(primary, fallback).invoke({"messages": [HumanMessage("Як скинути пароль?")]})
