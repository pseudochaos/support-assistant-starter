"""How the fakes for agent tests behave. Course file: do not edit, the next practical may update it."""

from fakes import USAGE, FakeKnowledgeBase, FakeModel, tool_call
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


@tool
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base."""
    return ""


def test_tool_call_asks_for_one_action_with_a_unique_id():
    first = tool_call("create_ticket", subject="Тема", summary="Суть")
    second = tool_call("create_ticket", subject="Тема", summary="Суть")

    assert [(c["name"], c["args"]) for c in first.tool_calls] == [("create_ticket", {"subject": "Тема", "summary": "Суть"})]
    assert first.tool_calls[0]["id"] != second.tool_calls[0]["id"]


def test_fake_returns_an_ai_message_as_is_with_usage():
    model = FakeModel(replies=[tool_call("search_knowledge_base", query="пароль")])

    reply = model.invoke("Як скинути пароль?")

    assert isinstance(reply, AIMessage)
    assert reply.tool_calls[0]["args"] == {"query": "пароль"}
    assert reply.usage_metadata == USAGE


def test_bind_tools_keeps_the_scripted_replies_and_records_the_tools():
    model = FakeModel(replies=["Відповідь"])

    bound = model.bind_tools([search_knowledge_base])

    assert bound.invoke("...").text == "Відповідь"
    assert model.bound_tool_names == ["search_knowledge_base"]


def test_fake_knowledge_base_filters_by_audience_and_k():
    kb = FakeKnowledgeBase()

    customer = kb.search("Як повернути гроші?", audience="customer")
    operator = kb.search("Як повернути гроші?", audience="operator")

    assert {d.metadata["audience"] for d in customer} == {"customer"}
    assert {d.metadata["audience"] for d in operator} == {"customer", "operator"}
    assert len(kb.search("...", audience="operator", k=1)) == 1
    assert kb.searches[:2] == [("Як повернути гроші?", "customer"), ("Як повернути гроші?", "operator")]


def test_fake_knowledge_base_takes_your_fragments():
    fragment = Document("Текст", id="plans#change-plan", metadata={"article_id": "plans", "title": "Тарифи", "audience": "customer"})

    assert FakeKnowledgeBase([fragment]).search("...", audience="customer") == [fragment]
