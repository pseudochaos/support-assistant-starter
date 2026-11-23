"""The agent for category A messages: the module is yours to write (tasks 2–4).

Contract: the course tests in tests/starter/ and the next practicals build the
agent with build_agent() and run it exactly as described there. Keep the
signature, the tool names and the Session fields; everything behind them —
tools, tiers, review card, limits, fallback, trace — is your design.
"""

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver

from .kb import Audience, KnowledgeBase
from .tickets import TicketStore

SEARCH_TOOL = "search_knowledge_base"
TICKET_TOOL = "create_ticket"


@dataclass
class Session:
    """Who is asking: set by the application from the login session, never by the model."""

    customer_id: str
    audience: Audience = "customer"


def build_agent(
    model: BaseChatModel,
    kb: KnowledgeBase,
    tickets: TicketStore,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build the agent and return it as a compiled LangGraph graph, e.g. from create_agent.

    It is run as
        agent.invoke({"messages": [HumanMessage(text)]},
                     {"configurable": {"thread_id": conversation_id}},
                     context=Session(...))
    and the result holds the conversation under "messages", the reply last.

    Every call to model is a step of the agent loop: classification and routing
    stay in your code outside the agent, so a test scripts the model's replies
    step by step.

    The model sees at least two tools: SEARCH_TOOL, which searches kb, and
    TICKET_TOOL, which creates a ticket in tickets and takes subject: str and
    summary: str from the model. Any argument you add to TICKET_TOOL has a
    default, so a call with only these two stays valid.

    Before any TICKET_TOOL call runs, the graph pauses with the interrupt of
    LangChain's HumanInTheLoopMiddleware in its default batched mode, one
    interrupt per model step: result["__interrupt__"][0].value holds
    "action_requests" and "review_configs", and the run continues with
    agent.invoke(Command(resume={"decisions": [...]}), config, context=...).
    The checkpointer keeps the paused state between those two calls.
    """
    raise NotImplementedError("build_agent() is not implemented yet: tasks 2–4")
