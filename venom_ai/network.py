"""Network: a supervisor that finishes a task by handing parts of it to a team.

    class Operations(Network):
        instructions = 'Finish the task with as few hand-offs as you can.'
        agents = [ResearchAgent, WriterAgent]
        workflows = [PublishWorkflow]
        tools = [todayDate]

    response = Operations().prompt('Write a short post on our new delivery times and publish it.')
    response.text
    response.delegations     # who was given what, in order, and what came back

A Router sends one message to one agent and is done. A Network keeps going: the supervisor
(a model) reads the task, hands a piece to an agent, a workflow or a tool, reads what came
back, and decides what is next, until the task is finished or it reaches its step limit.

The members do the work; the supervisor only coordinates. Each hand-off is a fresh request
to that member, so the supervisor writes everything the member needs into it.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from venom_ai.agent import Agent, AgentResponse
from venom_ai.exceptions import AiError
from venom_ai.manager import Ai
from venom_ai.memory import ConversationStore
from venom_ai.messages import Message, StreamEvent, Usage
from venom_ai.schema import summaryOf
from venom_ai.tools import Tool, _snake, asTool
from venom_ai.workflows import Workflow, WorkflowTool

SUPERVISOR = """You are the supervisor of a team. You finish the user's task by handing work to the members listed below, one piece at a time, and you do not do a member's work yourself.

How to work:
- Decide which member is right for the next piece of the task and call it. Write everything it needs into the request: a member sees only what you send it, never the conversation.
- Read what came back. If it is incomplete or wrong, ask again or ask another member. If more work is left, hand over the next piece.
- When the task is finished, answer the user with the result. Use what the members returned; never invent a result a member did not give you.
- If no member can do what is asked, say so plainly.

The members:
"""


@dataclass
class Delegation:
    """One hand-off the supervisor made."""

    kind: str               # 'agent', 'workflow' or 'tool'
    member: str             # the member's name
    task: Any = None        # what it was asked: the request to an agent, the input of a workflow or tool
    result: str = ""        # what came back, as the supervisor read it
    failed: bool = False

    def toDict(this) -> dict[str, Any]:
        return {"kind": this.kind, "member": this.member, "task": this.task, "result": this.result, "failed": this.failed}


@dataclass
class NetworkResponse(AgentResponse):
    """An AgentResponse, plus the hand-offs that led to it."""

    delegations: list[Delegation] = field(default_factory=list)

    def toDict(this) -> dict[str, Any]:
        return {**super().toDict(), "delegations": [delegation.toDict() for delegation in this.delegations]}


class MemberTool(Tool):
    """A member agent, as the supervisor sees it: something it can hand a task to. Unlike an
    agent listed in another agent's tools, a member does its whole job, its own tools
    included."""

    def __init__(this, agent: Any, *, name: str | None = None, description: str | None = None) -> None:
        this.agent = agent
        made = this.make()
        this.member = made.agentName()
        this.name = name or "agent_" + _snake(this.member)
        agentClass = agent if isinstance(agent, type) else type(agent)
        this.description = description or made.description or summaryOf(inspect.getdoc(agentClass) or "") \
            or f"Hand a task to the {this.member} agent."
        this.usages: list[Usage] = []
        this._lock = threading.Lock()

    def make(this) -> Agent:
        return this.agent() if isinstance(this.agent, type) else copy.copy(this.agent)

    def toolParameters(this) -> dict[str, Any]:
        return {"type": "object", "properties": {"task": {
            "type": "string", "description": "What this member should do, with every detail it needs."}},
            "required": ["task"], "additionalProperties": False}

    def handle(this, task: str, context: dict[str, Any] | None = None) -> str:
        member = this.make()
        member._conversationId, member._store = None, None
        member.using(**(context or {}))
        response = member.prompt(task)
        with this._lock:
            this.usages.append(response.usage)
        if response.pending:
            # Nobody is there to say yes inside a hand-off, so the action is left undone
            return (f"{this.member} did NOT do this. It needs the user's confirmation first: "
                    + "; ".join(action.summary for action in response.pending)
                    + ". Tell the user what is waiting; do not say it was done.")
        return f"{this.member} answered: {response.text}"

    def takeUsage(this) -> list[Usage]:
        with this._lock:
            taken, this.usages = this.usages, []
        return taken


class Network:
    # A short name, shown in responses. Empty means the class name in lower case.
    name: str = ""
    # One sentence on what this team is for.
    description: str = ""
    # Extra guidance for the supervisor, added to its own rules: priorities, tone, when to stop.
    instructions: str = ""
    # The members: agent classes or instances, workflow classes or instances, and tools.
    agents: list[Any] = []
    workflows: list[Any] = []
    tools: list[Any] = []
    # The provider and model the supervisor runs on. Empty means the defaults.
    provider: str | None = None
    model: str | None = None
    # How many times the supervisor may think (each round of hand-offs is one) before it must answer.
    maxSteps: int = 8
    # At the step limit: True asks the supervisor for its best answer from what it has;
    # False raises MaxStepsExceeded.
    answerAtStepLimit: bool = True
    # The most hand-offs one task may make. None means no limit beyond maxSteps.
    maxDelegations: int | None = None
    # Guardrails on the task as it comes in and on the supervisor's final answer, as on an Agent.
    inputGuardrails: list[Any] = []
    outputGuardrails: list[Any] = []
    blockedAnswer: str | None = None

    def __init__(this) -> None:
        this._conversationId: str | None = None
        this._store: ConversationStore | None = None
        this.context: dict[str, Any] = {}

    # Setting up -----------------------------------------------------------------------------------

    def using(this, **context: Any) -> Network:
        """What this request is about, passed on to every member: using(user=request.user())."""
        this.context = {**this.context, **context}
        return this

    def conversation(this, conversationId: str | None = None, store: ConversationStore | None = None) -> Network:
        """Remember the supervisor's side of the conversation, so a follow-up task knows what
        was done before."""
        this._conversationId = conversationId or uuid.uuid4().hex
        this._store = store
        return this

    def networkName(this) -> str:
        return this.name or type(this).__name__.lower()

    # The team -------------------------------------------------------------------------------------

    def members(this) -> list[tuple[str, Tool]]:
        """Every member as a tool the supervisor can call, with its kind: 'agent', 'workflow' or 'tool'."""
        listed: list[tuple[str, Tool]] = []
        listed += [("agent", MemberTool(agent)) for agent in this.agents]
        listed += [("workflow", WorkflowTool(workflow)) for workflow in this.workflows]
        listed += [("tool", asTool(candidate)) for candidate in this.tools]
        if not listed:
            raise AiError(f"{type(this).__name__} has no members. List agents, workflows or tools.")
        names = [member.toolName() for _kind, member in listed]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise AiError(f"{type(this).__name__} has two members named {', '.join(repeated)}. Give one of them another name.")
        return listed

    def supervisorInstructions(this, members: list[tuple[str, Tool]]) -> str:
        listed = "\n".join(f"- {member.toolName()} ({kind}): {member.toolDescription() or 'No description.'}"
                           for kind, member in members)
        extra = "\n\n" + this.instructions.strip() if this.instructions.strip() else ""
        return SUPERVISOR + listed + extra

    def supervisor(this, members: list[tuple[str, Tool]]) -> Agent:
        """The agent that coordinates: its tools are the members."""
        agent = Agent()
        agent.name = this.networkName()
        agent.instructions = this.supervisorInstructions(members)
        agent.tools = [member for _kind, member in members]
        agent.provider, agent.model = this.provider, this.model
        agent.maxSteps, agent.answerAtStepLimit, agent.maxToolCalls = this.maxSteps, this.answerAtStepLimit, this.maxDelegations
        agent.inputGuardrails, agent.outputGuardrails = list(this.inputGuardrails), list(this.outputGuardrails)
        agent.blockedAnswer = this.blockedAnswer
        agent.using(**this.context)
        if this._conversationId:
            agent.conversation(this._conversationId, this._store)
        return agent

    # Running --------------------------------------------------------------------------------------

    def prompt(this, text: str, history: list[Message] | None = None, images: Any = None) -> NetworkResponse:
        """Give the team a task and return the supervisor's final answer."""
        return _finished(this.events(text, history, images, streaming=False))

    def stream(this, text: str, history: list[Message] | None = None, images: Any = None) -> Iterator[StreamEvent]:
        """Give the team a task and yield what happens: every hand-off as a 'tool_call' and
        'tool_result', the supervisor's answer as 'text', then 'done' with the NetworkResponse."""
        return this.events(text, history, images, streaming=True)

    def confirm(this) -> NetworkResponse:
        """The user said yes to a tool of the network's own that was waiting (one marked
        writes=True in `tools`). Needs conversation()."""
        return _finished(this.events(None, None, None, streaming=False, decision="confirm"))

    def reject(this, reason: str = "") -> NetworkResponse:
        """The user said no: the waiting tool is not run, and the supervisor is told."""
        return _finished(this.events(None, None, None, streaming=False, decision="reject", reason=reason))

    def events(this, text: str | None, history: list[Message] | None, images: Any, *, streaming: bool,
               decision: str | None = None, reason: str = "") -> Iterator[StreamEvent]:
        members = this.members()
        kinds = {member.toolName(): (kind, _memberName(member)) for kind, member in members}
        delegations: list[Delegation] = []
        running = this.supervisor(members).run(text, history, streaming=streaming, images=images, decision=decision, reason=reason)
        for event in running:
            if event.type == "tool_result" and event.toolCall is not None and event.toolCall.name in kinds:
                kind, member = kinds[event.toolCall.name]
                arguments = event.toolCall.arguments
                handOff = Delegation(kind, member, arguments.get("task") if kind == "agent" else arguments,
                                     event.toolResult.content, event.toolResult.isError)
                delegations.append(handOff)
                Ai.emit("delegated", {"network": this, "delegation": handOff})
            if event.type in ("done", "confirmation"):
                values = {one.name: getattr(event.response, one.name) for one in dataclasses.fields(AgentResponse)}
                event = StreamEvent(event.type, response=NetworkResponse(**values, delegations=list(delegations)))
            yield event


def _memberName(member: Tool) -> str:
    """The name a delegation is recorded under: the agent's or the workflow's own, else the tool's."""
    if isinstance(member, MemberTool):
        return member.member
    if isinstance(member, WorkflowTool):
        return member.workflow.workflowName()
    return member.toolName()


def _finished(events: Iterator[StreamEvent]) -> NetworkResponse:
    response: NetworkResponse | None = None
    for event in events:
        if event.type == "done":
            response = event.response
    assert response is not None
    return response
