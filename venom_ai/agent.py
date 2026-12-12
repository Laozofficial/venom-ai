"""Agent: instructions, tools and a model, run in a loop until the model has its answer.

    class SupportAgent(Agent):
        instructions = 'You help customers with their orders. Be brief.'
        tools = [orderStatus, RefundOrder]

    response = SupportAgent().prompt('Where is order 1042?')
    response.text

The loop: send the conversation to the model; if it asks for tools, run them and send the
results back; repeat until it answers in words or reaches maxSteps.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from venom_ai.exceptions import MaxStepsExceeded, ModelRefused, ProviderError, RateLimited, StructuredOutputError
from venom_ai.manager import Ai
from venom_ai.memory import ConversationStore, trimHistory
from venom_ai.messages import (
    STOP_LENGTH,
    STOP_PAUSE,
    STOP_REFUSAL,
    Message,
    ProviderRequest,
    ProviderResponse,
    StreamEvent,
    ToolCall,
    ToolResult,
    Usage,
)
from venom_ai.providers.base import Provider
from venom_ai.schema import coerce, schemaFor, validate
from venom_ai.tools import Tool, asTool


@dataclass
class AgentResponse:
    """What a run produced. str(response) is the answer."""

    text: str = ""
    data: Any = None                                   # the structured answer, when the agent has a schema
    usage: Usage = field(default_factory=Usage)        # tokens across every step
    steps: int = 0                                     # how many times the model was called
    toolCalls: list[ToolCall] = field(default_factory=list)
    toolResults: list[ToolResult] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)   # the whole conversation, history included
    stopReason: str = ""
    model: str = ""
    provider: str = ""
    conversationId: str | None = None

    def __str__(this) -> str:
        return this.text

    def toDict(this) -> dict[str, Any]:
        return {"text": this.text, "data": this.data, "usage": this.usage.toDict(), "steps": this.steps,
                "toolCalls": [call.toDict() for call in this.toolCalls], "stopReason": this.stopReason,
                "model": this.model, "provider": this.provider, "conversationId": this.conversationId}

    def toResponse(this) -> Any:
        """Returned from a Venom controller, a response is sent as JSON."""
        from starlette.responses import JSONResponse

        return JSONResponse(this.toDict())


class Agent:
    # What the model is told about its job. Override instructionsFor() to build it per run.
    instructions: str = ""
    # A provider name from config/ai.py; empty means the default provider.
    provider: str | None = None
    # Providers to try, in order, when the first cannot be reached or keeps failing.
    fallback: list[str] = []
    # A model name; empty means the provider's configured model.
    model: str | None = None
    # Functions marked with @tool, Tool classes or Tool instances.
    tools: list[Any] = []
    # A dataclass, TypedDict or JSON Schema: the answer comes back in that shape, as response.data.
    schema: Any = None
    # How many times the model may be called in one run before the agent gives up.
    maxSteps: int | None = None
    maxTokens: int | None = None
    temperature: float | None = None
    # 'low', 'medium', 'high'... : how hard the model thinks, on models that accept it.
    effort: str | None = None
    # How many past messages are sent with a new one. None sends the whole conversation.
    maxHistory: int | None = None
    # Extra arguments passed to the provider's own call, for features only one provider has.
    options: dict[str, Any] = {}
    # How many times the model is asked to correct a structured answer that does not fit.
    schemaRetries: int = 1

    def __init__(this) -> None:
        this._conversationId: str | None = None
        this._store: ConversationStore | None = None

    # What a subclass may override ---------------------------------------------------------------

    def instructionsFor(this) -> str:
        return this.instructions

    def toolsFor(this) -> list[Any]:
        return list(this.tools)

    def approve(this, call: ToolCall) -> bool | str:
        """Asked before a tool with needsApproval runs. Return True to run it; False, or a
        sentence saying why not, to refuse. Refused by default: say yes on purpose."""
        return False

    def beforeTool(this, call: ToolCall) -> None:
        """Called before every tool runs."""

    def afterTool(this, call: ToolCall, result: ToolResult) -> None:
        """Called after every tool ran."""

    # Conversations ------------------------------------------------------------------------------

    def conversation(this, conversationId: str | None = None, store: ConversationStore | None = None) -> Agent:
        """Remember this conversation: earlier messages are loaded before the model is called
        and the new ones saved after. With no id, a new one is made; read it from response.conversationId."""
        this._conversationId = conversationId or uuid.uuid4().hex
        this._store = store
        return this

    def forget(this) -> Agent:
        """Delete the stored messages of the current conversation."""
        if this._conversationId:
            (this._store or Ai.memory()).forget(this._conversationId)
        return this

    # Running ------------------------------------------------------------------------------------

    def prompt(this, text: str, history: list[Message] | None = None) -> AgentResponse:
        """Run the agent on one message and return its answer."""
        response: AgentResponse | None = None
        for event in this.run(text, history, streaming=False):
            if event.type == "done":
                response = event.response
        assert response is not None
        return response

    def stream(this, text: str, history: list[Message] | None = None) -> Iterator[StreamEvent]:
        """Run the agent and yield what happens as it happens: pieces of text, tools starting
        and finishing, and a final 'done' event carrying the AgentResponse."""
        return this.run(text, history, streaming=True)

    def queue(this, text: str, **options: Any) -> Any:
        """Run the agent on the queue instead of in the request. In a Venom app only."""
        from venom_ai.venom import RunAgent

        return RunAgent.dispatch(f"{type(this).__module__}.{type(this).__qualname__}", text,
                                 conversationId=this._conversationId, **options)

    def run(this, text: str, history: list[Message] | None, *, streaming: bool) -> Iterator[StreamEvent]:
        store = (this._store or Ai.memory()) if this._conversationId else None
        earlier = list(history) if history is not None else (store.load(this._conversationId) if store else [])
        messages = [*earlier, Message.user(text)]
        tools = {tool.toolName(): tool for tool in (asTool(candidate) for candidate in this.toolsFor())}
        schema = schemaFor(this.schema) if this.schema is not None else None
        maxSteps = this.maxSteps or int(Ai.config("max_steps", 10) or 10)
        result = AgentResponse(conversationId=this._conversationId)
        providers = [this.provider, *this.fallback]
        schemaRetriesLeft = this.schemaRetries

        while True:
            if result.steps >= maxSteps:
                result.messages = messages
                this.remember(store, messages)
                raise MaxStepsExceeded(
                    f"{type(this).__name__} was still calling tools after {maxSteps} steps. "
                    "Raise maxSteps, or give it fewer or broader tools.", result)
            request = ProviderRequest(
                model=this.model or "", messages=list(trimHistory(messages, this.maxHistory)),
                instructions=this.instructionsFor(), tools=list(tools.values()), schema=schema, maxTokens=this.maxTokens,
                temperature=this.temperature, effort=this.effort, options=dict(this.options))
            Ai.emit("prompting", {"agent": this, "request": request, "step": result.steps + 1})
            answer: ProviderResponse | None = None
            for piece in this.callProvider(providers, request, streaming):
                if isinstance(piece, ProviderResponse):
                    answer = piece
                else:
                    yield StreamEvent("text", text=piece)
            assert answer is not None
            result.steps += 1
            result.usage.add(answer.usage)
            result.model, result.provider, result.stopReason = answer.model, answer.provider, answer.stopReason
            messages.append(answer.toMessage())
            Ai.emit("responded", {"agent": this, "response": answer, "step": result.steps})

            if answer.stopReason == STOP_REFUSAL:
                result.messages = messages
                raise ModelRefused(answer.refusal or "The model declined the request.", result)
            if answer.stopReason == STOP_PAUSE:
                continue  # a long turn the provider paused: sending the conversation again resumes it
            if answer.toolCalls:
                results: list[ToolResult] = []
                for call in answer.toolCalls:
                    yield StreamEvent("tool_call", toolCall=call)
                for call, toolResult in zip(answer.toolCalls, this.runTools(tools, answer.toolCalls)):
                    results.append(toolResult)
                    yield StreamEvent("tool_result", toolCall=call, toolResult=toolResult)
                result.toolCalls.extend(answer.toolCalls)
                result.toolResults.extend(results)
                messages.append(Message.tool(results))
                continue

            result.text = answer.text
            if schema is not None:
                problems = this.readStructured(result, schema, truncated=answer.stopReason == STOP_LENGTH)
                if problems:
                    if schemaRetriesLeft <= 0:
                        this.remember(store, messages)
                        raise StructuredOutputError(
                            "The model's answer did not match the schema: " + " ".join(problems), text=answer.text, errors=problems)
                    schemaRetriesLeft -= 1
                    messages.append(Message.user(
                        "That answer did not match the required JSON shape: " + " ".join(problems)
                        + " Answer again with only the corrected JSON."))
                    continue
            break

        result.messages = messages
        this.remember(store, messages)
        yield StreamEvent("done", response=result)

    def remember(this, store: ConversationStore | None, messages: list[Message]) -> None:
        if store is not None and this._conversationId:
            store.save(this._conversationId, messages, type(this).__name__)

    # Providers: retry, then fail over -----------------------------------------------------------

    def callProvider(this, providers: list[str | None], request: ProviderRequest, streaming: bool) -> Iterator[str | ProviderResponse]:
        """Call the first provider. A failure that may pass (a rate limit, an overload, a dropped
        connection) is retried with a growing wait; when it does not pass, the next provider in
        `fallback` is tried. A failure that will not pass (a bad request) is raised at once."""
        retries = int(Ai.config("retries", 2) or 0)
        lastError: Exception | None = None
        for position, name in enumerate(providers):
            provider = Ai.provider(name)
            attempt = this.requestFor(provider, request, firstChoice=position == 0)
            for tryNumber in range(retries + 1):
                sentText = False
                try:
                    if streaming:
                        for piece in provider.stream(attempt):
                            sentText = sentText or isinstance(piece, str)
                            yield piece
                    else:
                        yield provider.send(attempt)
                    return
                except ProviderError as error:
                    lastError = error
                    # Text already shown to the user cannot be taken back, so a stream that
                    # broke halfway is not started again
                    if not error.retryable or sentText:
                        raise
                    if tryNumber < retries:
                        wait = min(error.retryAfter if isinstance(error, RateLimited) and error.retryAfter else 0.5 * (2 ** tryNumber), 30)
                        Ai.emit("retrying", {"agent": this, "provider": provider.name, "error": error, "wait": wait})
                        Ai.sleep(wait)
            if position < len(providers) - 1:
                Ai.emit("failed_over", {"agent": this, "from": provider.name, "to": providers[position + 1], "error": lastError})
        assert lastError is not None
        raise lastError

    def requestFor(this, provider: Provider, request: ProviderRequest, *, firstChoice: bool) -> ProviderRequest:
        """The agent's model name belongs to its first provider. A fallback provider uses its own."""
        if firstChoice:
            return request
        return ProviderRequest(model="", messages=request.messages, instructions=request.instructions, tools=request.tools,
                               schema=request.schema, maxTokens=request.maxTokens, temperature=request.temperature,
                               effort=None, options={})

    # Tools --------------------------------------------------------------------------------------

    def runTools(this, tools: dict[str, Tool], calls: list[ToolCall]) -> list[ToolResult]:
        """Run every call the model made in one turn, side by side when there are several, and
        give the results back in the order the calls came."""
        if len(calls) == 1:
            return [this.runTool(tools, calls[0])]
        with ThreadPoolExecutor(max_workers=min(len(calls), 8)) as pool:
            return list(pool.map(lambda call: this.runTool(tools, call), calls))

    def runTool(this, tools: dict[str, Tool], call: ToolCall) -> ToolResult:
        tool = tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, call.name, f"There is no tool named '{call.name}'. Available tools: "
                              f"{', '.join(tools) or 'none'}.", isError=True)
        if tool.needsApproval:
            verdict = this.approve(call)
            if verdict is not True:
                reason = verdict if isinstance(verdict, str) and verdict else "This action was not approved."
                return ToolResult(call.id, call.name, reason, isError=True)
        this.beforeTool(call)
        Ai.emit("tool_calling", {"agent": this, "call": call})
        result = tool.run(call)
        Ai.emit("tool_called", {"agent": this, "call": call, "result": result, "error": tool.lastError if result.isError else None})
        this.afterTool(call, result)
        return result

    # Structured answers -------------------------------------------------------------------------

    def readStructured(this, result: AgentResponse, schema: dict[str, Any], *, truncated: bool) -> list[str]:
        """Parse and check the answer. Returns what is wrong with it, or nothing when it fits."""
        if truncated:
            return ["The answer was cut off before it finished. Raise maxTokens."]
        try:
            parsed = json.loads(_jsonPart(result.text))
        except ValueError:
            return ["The answer was not valid JSON."]
        problems = validate(parsed, schema)
        if not problems:
            result.data = coerce(parsed, this.schema)
        return problems


def _jsonPart(text: str) -> str:
    """The JSON in an answer, without a code fence a model may have wrapped around it."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()
