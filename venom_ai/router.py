"""Router: one front door, several specialist agents.

    class HelpDesk(Router):
        agents = [OrdersAgent, BillingAgent, GeneralAgent]

    response = HelpDesk().using(user=user).conversation(conversationId).prompt(message)
    response.agent   # 'orders'

Each message goes to exactly one agent, so that agent's model sees only its own tools and
picks the right one more reliably than a single agent holding every tool.

The choice is made in a fixed order, cheapest first:

1. pick(): your own code, when you override it.
2. Keywords: the agent whose `keywords` appear in the message.
3. The model: one short question, asked only when the keywords did not settle it.
4. The fallback agent.

A follow-up stays with the agent the conversation is already with, unless the new message
clearly belongs to another one.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from typing import Any

from venom_ai.agent import Agent, AgentResponse, splitState
from venom_ai.exceptions import AiError
from venom_ai.manager import Ai
from venom_ai.memory import ConversationStore
from venom_ai.messages import Message, StreamEvent


class Router:
    # The agent classes a message can go to.
    agents: list[Any] = []
    # The agent used when nothing else matched. Empty means the last one in `agents`.
    fallback: Any = None
    # False: never ask the model; keywords, pick() and the fallback decide.
    askModel: bool = True
    # The provider and model for the routing question. Empty means the defaults. A small,
    # fast model is enough.
    provider: str | None = None
    model: str | None = None
    # How many keyword hits for another agent it takes to leave the current one mid-conversation.
    switchAfter: int = 2

    def __init__(this) -> None:
        this._conversationId: str | None = None
        this._store: ConversationStore | None = None
        this.context: dict[str, Any] = {}
        # How the last choice was made: 'pick', 'keywords', 'model', 'stayed' or 'fallback'
        this.method = ""

    # Setting up -----------------------------------------------------------------------------------

    def using(this, **context: Any) -> Router:
        """What this request is about, passed on to the chosen agent: using(user=request.user())."""
        this.context = {**this.context, **context}
        return this

    def conversation(this, conversationId: str | None = None, store: ConversationStore | None = None) -> Router:
        this._conversationId = conversationId or uuid.uuid4().hex
        this._store = store
        return this

    # Choosing -------------------------------------------------------------------------------------

    def pick(this, text: str) -> Any:
        """Override to choose an agent in code. Return an agent class or its name, or None to
        let the router decide."""
        return None

    def named(this) -> dict[str, Any]:
        return {this.make(agentClass).agentName(): agentClass for agentClass in this.agents}

    def make(this, agentClass: Any) -> Agent:
        return agentClass() if isinstance(agentClass, type) else agentClass

    def keywordHits(this, text: str) -> dict[str, int]:
        """How many of each agent's keywords appear in the message, as whole words."""
        hits: dict[str, int] = {}
        lowered = text.lower()
        for name, agentClass in this.named().items():
            words = [str(word).lower() for word in getattr(agentClass, "keywords", [])]
            hits[name] = sum(1 for word in words if word and re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", lowered))
        return hits

    def route(this, text: str, current: str | None = None) -> str:
        """The name of the agent this message goes to."""
        named = this.named()
        if not named:
            raise AiError(f"{type(this).__name__} has no agents. List agent classes in `agents`.")
        chosen = this.pick(text)
        if chosen is not None:
            name = chosen if isinstance(chosen, str) else this.make(chosen).agentName()
            if name in named:
                this.method = "pick"
                return name
        hits = this.keywordHits(text)
        best = max(hits.values(), default=0)
        leaders = [name for name, count in hits.items() if count == best and best > 0]
        if current in named:
            # Mid-conversation: stay, unless another agent is clearly meant
            if len(leaders) == 1 and leaders[0] != current and best >= this.switchAfter and hits.get(current, 0) == 0:
                this.method = "keywords"
                return leaders[0]
            this.method = "stayed"
            return current
        if len(leaders) == 1:
            this.method = "keywords"
            return leaders[0]
        if this.askModel:
            asked = this.askTheModel(text, named)
            if asked in named:
                this.method = "model"
                return asked
        this.method = "fallback"
        fallback = this.fallback if this.fallback is not None else this.agents[-1]
        return this.make(fallback).agentName()

    def askTheModel(this, text: str, named: dict[str, Any]) -> str | None:
        """One short question to the model: which of these agents is this message for?"""
        listed = "\n".join(f"- {name}: {getattr(agentClass, 'description', '') or 'No description.'}"
                           for name, agentClass in named.items())
        instructions = ("You sort messages. Reply with JSON only, in the form {\"agent\": \"name\"}, naming the one "
                        "agent from this list that should handle the user's message, or {\"agent\": null} if none fits.\n" + listed)
        settings = {key: value for key, value in (("provider", this.provider), ("model", this.model)) if value}
        try:
            answer = Ai.agent(instructions, **settings).prompt(text).text
            start, end = answer.find("{"), answer.rfind("}")
            chosen = json.loads(answer[start:end + 1]).get("agent") if start != -1 and end > start else None
        except (AiError, ValueError, AttributeError):
            return None  # routing never takes a request down: the fallback agent answers
        return chosen if isinstance(chosen, str) else None

    # Running --------------------------------------------------------------------------------------

    def current(this) -> str | None:
        """The agent the stored conversation is with."""
        if not this._conversationId:
            return None
        _messages, state = splitState((this._store or Ai.memory()).load(this._conversationId))
        return state.get("agent")

    def agentFor(this, name: str) -> Agent:
        agent = this.make(this.named()[name])
        agent.using(**this.context)
        agent._routed = name
        if this._conversationId:
            agent.conversation(this._conversationId, this._store)
        return agent

    def prompt(this, text: str, history: list[Message] | None = None, images: Any = None) -> AgentResponse:
        name = this.route(text, this.current())
        Ai.emit("routed", {"router": this, "agent": name, "method": this.method})
        return this.agentFor(name).prompt(text, history, images)

    def stream(this, text: str, history: list[Message] | None = None, images: Any = None) -> Iterator[StreamEvent]:
        name = this.route(text, this.current())
        Ai.emit("routed", {"router": this, "agent": name, "method": this.method})
        yield StreamEvent("agent", text=name)
        yield from this.agentFor(name).stream(text, history, images)

    def waitingAgent(this) -> Agent:
        name = this.current()
        if name not in this.named():
            raise ValueError("There is no action waiting for confirmation in this conversation.")
        return this.agentFor(name)

    def confirm(this) -> AgentResponse:
        """The user said yes to the action the conversation's agent was waiting on."""
        return this.waitingAgent().confirm()

    def reject(this, reason: str = "") -> AgentResponse:
        return this.waitingAgent().reject(reason)

    def streamConfirm(this) -> Iterator[StreamEvent]:
        return this.waitingAgent().streamConfirm()

    def streamReject(this, reason: str = "") -> Iterator[StreamEvent]:
        return this.waitingAgent().streamReject(reason)

    def pendingActions(this) -> list[Any]:
        name = this.current()
        return this.agentFor(name).pendingActions() if name in this.named() else []
