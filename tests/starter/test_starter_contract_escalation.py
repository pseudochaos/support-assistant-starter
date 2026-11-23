"""Contract of build_agent() that the next practicals rely on: its shape, not its behaviour.

Skipped while build_agent() raises NotImplementedError. Once it is implemented,
these tests check only how the agent is called and what it returns: a reply,
a pause before create_ticket in LangChain's human-in-the-loop format, and the
tools the model sees. No ticket before the decision, reject, edit, limits,
idempotency and the audience from the session are for your own tests (task 7).
Course file: do not edit.
"""

import pytest
from fakes import FakeKnowledgeBase, FakeModel, tool_call
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from support_assistant.agent import SEARCH_TOOL, TICKET_TOOL, Session, build_agent
from support_assistant.tickets import TicketStore


def run(model, tmp_path, text="Як скинути пароль?"):
    try:
        agent = build_agent(model, FakeKnowledgeBase(), TicketStore(tmp_path / "tickets.jsonl"), checkpointer=InMemorySaver())
    except NotImplementedError as e:
        pytest.skip(str(e))
    return agent.invoke(
        {"messages": [HumanMessage(text)]},
        {"configurable": {"thread_id": "contract"}},
        context=Session(customer_id="c-1"),
    )


def test_text_reply_of_the_model_ends_the_run(tmp_path):
    result = run(FakeModel(replies=["Натисніть «Забули пароль?» на сторінці входу."]), tmp_path)

    assert "__interrupt__" not in result
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].text == "Натисніть «Забули пароль?» на сторінці входу."


def test_create_ticket_pauses_for_human_review(tmp_path):
    model = FakeModel(replies=[tool_call(TICKET_TOOL, subject="Повернення коштів", summary="Клієнт просить повернення")])

    result = run(model, tmp_path, "Поверніть гроші за підписку")

    assert "__interrupt__" in result
    request = result["__interrupt__"][0].value
    assert request["action_requests"][0]["name"] == TICKET_TOOL
    config = next(c for c in request["review_configs"] if c["action_name"] == TICKET_TOOL)
    assert {"approve", "edit", "reject"} <= set(config["allowed_decisions"])


def test_model_sees_search_and_ticket_tools(tmp_path):
    model = FakeModel(replies=["Відповідь"])

    run(model, tmp_path)

    assert {SEARCH_TOOL, TICKET_TOOL} <= set(model.bound_tool_names)
