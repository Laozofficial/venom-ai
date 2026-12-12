"""Tools: ordinary Python the model is allowed to call.

A tool is a function with type hints and a docstring, marked with @tool:

    @tool
    def orderStatus(orderNumber: str) -> dict:
        '''Look up where an order is.

        orderNumber: The number printed on the receipt.
        '''
        return Order.where('number', orderNumber).firstOrFail().only('status', 'eta')

or a class, when it needs settings or more room:

    class RefundOrder(Tool):
        description = 'Refund an order to the customer.'
        needsApproval = True

        def handle(this, orderNumber: str, reason: str) -> str:
            ...
"""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Callable
from typing import Any

from venom_ai.exceptions import ToolError
from venom_ai.messages import ToolCall, ToolResult
from venom_ai.schema import schemaForFunction, summaryOf, validate


class Tool:
    """Something an agent can call. Subclass it and write handle(), or use @tool on a function."""

    name: str = ""
    description: str = ""
    # A JSON Schema for the arguments. Left empty, it is read from handle()'s type hints.
    parameters: dict[str, Any] | None = None
    # True means the agent asks its approve() before running this tool: for refunds, emails,
    # deletions and anything else that should not happen on the model's word alone.
    needsApproval: bool = False
    # True for a tool that changes something: sends, pays, deletes, updates. The agent stops
    # and asks the user to confirm before it runs, unless the agent's approve() says otherwise.
    writes: bool = False
    # A permission the agent must have to call this tool, such as 'orders:refund'.
    permission: str = ""
    # What a writing tool returns in sandbox mode, where nothing is really changed.
    sample: Any = None

    def handle(this, **arguments: Any) -> Any:
        raise NotImplementedError(f"{type(this).__name__} needs a handle() method.")

    def toolName(this) -> str:
        return this.name or _snake(type(this).__name__)

    def toolDescription(this) -> str:
        return this.description or summaryOf(inspect.getdoc(type(this)) or "") or summaryOf(inspect.getdoc(this.handle) or "")

    def toolParameters(this) -> dict[str, Any]:
        if this.parameters is not None:
            return this.parameters
        return schemaForFunction(this.handle)

    def target(this) -> Callable[..., Any]:
        """The code that does the work: handle(), or the function behind a @tool."""
        return this.handle

    def wantsContext(this) -> bool:
        """A tool that names an input `context` is given the agent's context: the current user
        and whatever else the controller passed with agent.using(...)."""
        try:
            return "context" in inspect.signature(this.target()).parameters
        except (TypeError, ValueError):
            return False

    def run(this, call: ToolCall, context: dict[str, Any] | None = None) -> ToolResult:
        """Check the arguments, call handle(), and turn whatever happens into a result the model
        can read. A tool never takes the whole run down: a failure is reported to the model."""
        if "__invalid_arguments__" in call.arguments:
            return ToolResult(call.id, call.name, "The arguments were not valid JSON. Call the tool again with a complete JSON object.", isError=True)
        problems = validate(call.arguments, this.toolParameters())
        if problems:
            return ToolResult(call.id, call.name, "The arguments were not valid: " + " ".join(problems), isError=True)
        try:
            extra = {"context": context if context is not None else {}} if this.wantsContext() else {}
            return ToolResult(call.id, call.name, asText(this.handle(**call.arguments, **extra)))
        except ToolError as error:
            return ToolResult(call.id, call.name, str(error) or "The tool failed.", isError=True)
        except Exception as error:  # noqa: BLE001  (the model is told; the agent decides whether to log)
            this.lastError = error
            return ToolResult(call.id, call.name, f"The tool failed: {type(error).__name__}: {error}", isError=True)

    lastError: Exception | None = None


class FunctionTool(Tool):
    """A function wrapped as a tool. Calling it calls the function, so it still works as code."""

    def __init__(this, function: Callable[..., Any], *, name: str | None = None, description: str | None = None,
                 needsApproval: bool = False, writes: bool = False, permission: str = "", sample: Any = None) -> None:
        this.function = function
        this.name = name or function.__name__
        this.description = description or summaryOf(inspect.getdoc(function) or "")
        this.needsApproval = needsApproval
        this.writes = writes
        this.permission = permission
        this.sample = sample
        this.__name__ = function.__name__
        this.__doc__ = function.__doc__

    def handle(this, **arguments: Any) -> Any:
        return this.function(**arguments)

    def toolParameters(this) -> dict[str, Any]:
        return schemaForFunction(this.function)

    def target(this) -> Callable[..., Any]:
        return this.function

    def __call__(this, *args: Any, **kwargs: Any) -> Any:
        return this.function(*args, **kwargs)


def tool(function: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None,
         needsApproval: bool = False, writes: bool = False, permission: str = "", sample: Any = None) -> Any:
    """Mark a function as a tool. Its name, docstring and inputs become what the model sees.
    writes=True marks a tool that changes something, so the user is asked before it runs."""
    def wrap(target: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(target, name=name, description=description, needsApproval=needsApproval,
                            writes=writes, permission=permission, sample=sample)

    return wrap(function) if function is not None else wrap


class AgentTool(Tool):
    """Another agent, used as a tool: the first agent asks it one question and gets its answer
    back as data. The agent that is asked may look things up but may not change anything, and
    cannot ask a third agent in turn."""

    def __init__(this, agent: Any, *, name: str | None = None, description: str | None = None) -> None:
        this.agent = agent
        agentClass = agent if isinstance(agent, type) else type(agent)
        this.name = name or "ask_" + _snake(agentClass.__name__)
        this.description = description or getattr(agentClass, "description", "") or summaryOf(inspect.getdoc(agentClass) or "") \
            or f"Ask the {agentClass.__name__} one question and get its answer."
        this.usages: list[Any] = []
        this._lock = threading.Lock()

    def toolParameters(this) -> dict[str, Any]:
        return {"type": "object", "properties": {"question": {
            "type": "string", "description": "The question to ask, with every detail the other agent needs."}},
            "required": ["question"], "additionalProperties": False}

    def handle(this, question: str, context: dict[str, Any] | None = None) -> str:
        import copy

        asked = this.agent() if isinstance(this.agent, type) else copy.copy(this.agent)
        asked._conversationId, asked._store = None, None
        asked._consulted = True
        asked.using(**(context or {}))
        response = asked.prompt(question)
        with this._lock:
            this.usages.append(response.usage)
        return f"{asked.agentName()} answered: {response.text}"

    def takeUsage(this) -> list[Any]:
        with this._lock:
            taken, this.usages = this.usages, []
        return taken


def asTool(candidate: Any) -> Tool:
    """A Tool from whatever an agent lists: a Tool, a Tool class, or a plain function."""
    if isinstance(candidate, Tool):
        return candidate
    if isinstance(candidate, type) and issubclass(candidate, Tool):
        return candidate()
    from venom_ai.agent import Agent

    if isinstance(candidate, Agent) or (isinstance(candidate, type) and issubclass(candidate, Agent)):
        return AgentTool(candidate)
    from venom_ai.workflows import Workflow, WorkflowTool

    if isinstance(candidate, Workflow) or (isinstance(candidate, type) and issubclass(candidate, Workflow)):
        return WorkflowTool(candidate)
    if callable(candidate):
        return FunctionTool(candidate)
    raise TypeError(f"{candidate!r} is not a tool. List a function, a Tool class or a Tool instance.")


def asTools(candidates: Any) -> list[Tool]:
    """Every Tool in what an agent lists. Most entries are one tool; something that offers
    several, such as an McpClient, hands them all over through its toTools()."""
    found: list[Tool] = []
    for candidate in candidates:
        offers = getattr(candidate, "toTools", None)
        if callable(offers) and not isinstance(candidate, type):
            found.extend(offers())
        else:
            found.append(asTool(candidate))
    return found


def asText(value: Any) -> str:
    """A tool's return value as text for the model: strings as they are, models and
    collections through their own toDict() or toArray(), everything else as JSON."""
    if value is None:
        return "Done."
    if isinstance(value, str):
        return value
    return json.dumps(_plain(value), default=str, ensure_ascii=False)


def _plain(value: Any) -> Any:
    for method in ("toArray", "toDict", "all"):
        converter = getattr(value, method, None)
        if callable(converter) and not isinstance(value, (dict, list, type)):
            try:
                return _plain(converter())
            except TypeError:
                continue
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    return value


def _snake(name: str) -> str:
    out: list[str] = []
    for index, character in enumerate(name):
        if character.isupper() and index and not name[index - 1].isupper():
            out.append("_")
        out.append(character.lower())
    return "".join(out)
