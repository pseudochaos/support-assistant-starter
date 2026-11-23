"""Examples of tests for your escalation code. This file is yours: change it with your code."""

from fakes import FakeKnowledgeBase

from support_assistant.tickets import TicketStore


def test_ticket_store_keeps_what_was_created(tmp_path):
    store = TicketStore(tmp_path / "tickets.jsonl")

    ticket_id = store.create(subject="Повернення коштів", summary="Клієнт просить повернення")

    (ticket,) = store.all()
    assert ticket["id"] == ticket_id
    assert ticket["subject"] == "Повернення коштів"


def test_fake_knowledge_base_records_the_audience_of_each_search():
    kb = FakeKnowledgeBase()

    found = kb.search("Як повернути гроші?", audience="customer")

    assert all(doc.metadata["audience"] == "customer" for doc in found)
    assert kb.searches == [("Як повернути гроші?", "customer")]

