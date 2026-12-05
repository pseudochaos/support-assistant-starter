"""Stand-ins for the provider and the knowledge base: tests run without network or API key.

FakeModel stands in for the chat model (structured output, plain text, tool
calls built with tool_call(), provider errors, slow replies with Slow),
FakeEmbeddings for the embedding model, and
FakeKnowledgeBase for KnowledgeBase.search(), so agent tests do not need a
working index.

Course file: do not edit, the next practical may update it.
"""

import time
from datetime import date
from typing import Literal
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


class InvalidOutput:
    """A model reply that does not match the schema."""

    def __init__(self, text: str):
        self.text = text


class Slow:
    """A reply that comes after a delay: FakeModel sleeps `seconds`, then gives `reply`.

    `reply` is any reply FakeModel accepts, an exception included: a provider
    that answers slowly and then fails. The fake has no timeout of its own, so
    a timeout set on the real model does not stop the sleep: Slow shows what
    your latency measurement, your deadline and your event log see.
    """

    def __init__(self, seconds: float, reply):
        self.seconds = seconds
        self.reply = reply


def tool_call(name: str, **args) -> AIMessage:
    """A model reply that asks for one action: tool `name` with these arguments.

    Each call gets a unique id, as a real model's tool calls do.
    """
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid4().hex[:8]}", "type": "tool_call"}])


class FakeModel(BaseChatModel):
    """Returns scripted replies in order and records what it received.

    A reply is one of: an instance of your schema (valid structured output),
    InvalidOutput (text that fails validation), an exception (a provider error
    or a timeout, raised as is), a string (a plain text answer) or an AIMessage,
    returned as is (tool_call() builds one that asks for an action); Slow wraps
    any of them in a delay.

    For a provider failure, script the exceptions from langchain_core.exceptions
    that the real model raises: ModelAPIError (the provider's server error,
    HTTP 5xx) and ModelRateLimitError (quota exhausted, HTTP 429). The Gemini
    integration raises subclasses of these, so code that catches them catches
    the real errors too. Not every error is one of them: a Gemini timeout
    arrives as httpx2.ReadTimeout from the HTTP client, neither TimeoutError nor
    ModelTimeoutError, and the Groq integration raises its own classes from the
    groq package. So code that hands over to an operator catches Exception.

    bind_tools() returns the model itself, so an agent gets the scripted
    replies; `bound_tools` keeps the tools of the latest binding and
    `bound_tool_names` their names, as the model would see them.
    """

    replies: list = Field(default_factory=list)
    received: list = Field(default_factory=list)
    bound_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _next(self, prompt):
        self.received.append(prompt)
        if not self.replies:
            raise AssertionError("FakeModel has no scripted replies left")
        reply = self.replies.pop(0)
        if isinstance(reply, Slow):
            time.sleep(reply.seconds)
            reply = reply.reply
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._next(messages)
        if isinstance(reply, AIMessage):
            message = reply if reply.usage_metadata else reply.model_copy(update={"usage_metadata": USAGE})
            return ChatResult(generations=[ChatGeneration(message=message)])
        text = reply.text if isinstance(reply, InvalidOutput) else str(reply)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text, usage_metadata=USAGE))])

    def bind_tools(self, tools, **kwargs):
        """Records the tools and returns the model itself: replies stay scripted."""
        self.bound_tools = list(tools)
        return self

    @property
    def bound_tool_names(self) -> list[str]:
        return [convert_to_openai_tool(t)["function"]["name"] for t in self.bound_tools]

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):
        """Mirrors the real contract, including include_raw=True with raw, parsed and parsing_error."""

        def call(prompt):
            reply = self._next(prompt)
            if isinstance(reply, InvalidOutput):
                raw = AIMessage(reply.text, usage_metadata=USAGE)
                error = OutputParserException(f"Invalid structured output: {reply.text!r}", llm_output=reply.text)
                if include_raw:
                    return {"raw": raw, "parsed": None, "parsing_error": error}
                raise error
            text = reply.model_dump_json() if isinstance(reply, BaseModel) else str(reply)
            raw = AIMessage(text, usage_metadata=USAGE)
            return {"raw": raw, "parsed": reply, "parsing_error": None} if include_raw else reply

        return RunnableLambda(call)


class FakeEmbeddings(DeterministicFakeEmbedding):
    """DeterministicFakeEmbedding from LangChain that also records every text it embeds.

    The same text always gets the same vector, and different texts get unrelated
    ones: similarity here says nothing about meaning. To make a fragment the
    nearest one to a question in a test, ask a question equal to its text.
    `embedded` lists every text sent for embedding, in order: a re-index of an
    unchanged corpus through your cache must not add anything to it.
    The vector also depends on `model`, so two fakes with different `model`
    are incompatible, like two real embedding models.
    """

    model: str = "fake-embedding"
    size: int = 64
    embedded: list = Field(default_factory=list)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return super().embed_documents([f"{self.model}:{t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        self.embedded.append(text)
        return super().embed_query(f"{self.model}:{text}")


DEFAULT_FRAGMENTS = [
    Document(
        "Відкрийте сторінку входу й натисніть «Забули пароль?». Посилання з листа дійсне 30 хвилин.",
        id="password-reset#how-to-reset",
        metadata={"article_id": "password-reset", "title": "Скидання пароля", "audience": "customer"},
    ),
    Document(
        "Повернення понад 5000 грн погоджує керівник команди білінгу. До погодження не називайте клієнту суми.",
        id="refund-procedure#how-to",
        metadata={
            "article_id": "refund-procedure",
            "title": "Повернення коштів за підписку — процедура",
            "audience": "operator",
        },
    ),
]


class FakeKnowledgeBase:
    """Stands in for KnowledgeBase: the same search() signature, no index and no embeddings.

    search() returns the fragments this audience may see, in the given order and
    at most k of them: a customer sees fragments with metadata audience
    "customer", an operator sees all. It does not rank by the question.
    `searches` records every call as (question, audience), so a test can check
    where the audience came from. Without arguments it holds DEFAULT_FRAGMENTS:
    one fragment for customers and one for operators.
    """

    VISIBLE = {"customer": {"customer"}, "operator": {"customer", "operator"}}

    def __init__(self, fragments: list[Document] | None = None) -> None:
        self.fragments = list(DEFAULT_FRAGMENTS if fragments is None else fragments)
        self.searches: list[tuple[str, str]] = []

    def search(
        self,
        question: str,
        *,
        audience: Literal["customer", "operator"],
        method: Literal["bm25", "semantic", "hybrid"] = "hybrid",
        k: int | None = None,
        period: date | None = None,
    ) -> list[Document]:
        self.searches.append((question, audience))
        visible = [d for d in self.fragments if d.metadata["audience"] in self.VISIBLE[audience]]
        return visible if k is None else visible[:k]
