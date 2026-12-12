"""The plain objects that travel between an agent, its tools and a provider.

They are provider-neutral: the same Message is sent to Claude or to OpenAI, and each driver
turns it into that provider's own shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"

# Why a model stopped, in venom-ai's own words. Each driver maps its provider's reasons to these.
STOP_END = "end"            # it finished its answer
STOP_TOOLS = "tools"        # it wants tools run
STOP_LENGTH = "length"      # it ran out of output tokens
STOP_REFUSAL = "refusal"    # it declined
STOP_PAUSE = "pause"        # the provider paused a long turn; send again to continue


@dataclass
class ToolCall:
    """The model asking for one tool to be run."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def toDict(this) -> dict[str, Any]:
        return {"id": this.id, "name": this.name, "arguments": this.arguments}


@dataclass
class ToolResult:
    """What a tool gave back, as text for the model. isError tells the model the call failed."""

    callId: str
    name: str
    content: str
    isError: bool = False

    def toDict(this) -> dict[str, Any]:
        return {"callId": this.callId, "name": this.name, "content": this.content, "isError": this.isError}


@dataclass
class Message:
    """One turn of a conversation.

    raw keeps the provider's own blocks for an assistant turn (reasoning blocks included), and
    provider says who wrote them. They are replayed unchanged to the same provider, which some
    models require, and ignored when the conversation moves to another provider.
    """

    role: str
    text: str = ""
    toolCalls: list[ToolCall] = field(default_factory=list)
    toolResults: list[ToolResult] = field(default_factory=list)
    provider: str | None = None
    raw: Any = None

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(USER, text)

    @classmethod
    def assistant(cls, text: str = "", toolCalls: list[ToolCall] | None = None) -> Message:
        return cls(ASSISTANT, text, toolCalls=list(toolCalls or []))

    @classmethod
    def tool(cls, results: list[ToolResult]) -> Message:
        return cls(TOOL, toolResults=list(results))

    def toDict(this) -> dict[str, Any]:
        stored: dict[str, Any] = {"role": this.role, "text": this.text}
        if this.toolCalls:
            stored["toolCalls"] = [call.toDict() for call in this.toolCalls]
        if this.toolResults:
            stored["toolResults"] = [result.toDict() for result in this.toolResults]
        if this.raw is not None:
            stored["provider"] = this.provider
            stored["raw"] = this.raw
        return stored

    @classmethod
    def fromDict(cls, stored: dict[str, Any]) -> Message:
        return cls(
            role=stored["role"], text=stored.get("text", ""),
            toolCalls=[ToolCall(**call) for call in stored.get("toolCalls", [])],
            toolResults=[ToolResult(**result) for result in stored.get("toolResults", [])],
            provider=stored.get("provider"), raw=stored.get("raw"))


@dataclass
class Usage:
    """Tokens used. Adding two Usages gives the total across the steps of a run."""

    inputTokens: int = 0
    outputTokens: int = 0
    cacheReadTokens: int = 0
    cacheWriteTokens: int = 0

    @property
    def totalTokens(this) -> int:
        return this.inputTokens + this.outputTokens + this.cacheReadTokens + this.cacheWriteTokens

    def add(this, other: Usage) -> Usage:
        this.inputTokens += other.inputTokens
        this.outputTokens += other.outputTokens
        this.cacheReadTokens += other.cacheReadTokens
        this.cacheWriteTokens += other.cacheWriteTokens
        return this

    def toDict(this) -> dict[str, int]:
        return {"inputTokens": this.inputTokens, "outputTokens": this.outputTokens,
                "cacheReadTokens": this.cacheReadTokens, "cacheWriteTokens": this.cacheWriteTokens,
                "totalTokens": this.totalTokens}


@dataclass
class ProviderRequest:
    """One call to a model, in provider-neutral terms."""

    model: str
    messages: list[Message]
    instructions: str = ""
    tools: list[Any] = field(default_factory=list)
    schema: dict[str, Any] | None = None
    maxTokens: int | None = None
    temperature: float | None = None
    effort: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderResponse:
    """What one call returned, in provider-neutral terms."""

    text: str = ""
    toolCalls: list[ToolCall] = field(default_factory=list)
    stopReason: str = STOP_END
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    provider: str = ""
    raw: Any = None
    refusal: str | None = None

    def toMessage(this) -> Message:
        return Message(ASSISTANT, this.text, toolCalls=list(this.toolCalls), provider=this.provider, raw=this.raw)


@dataclass
class StreamEvent:
    """One thing that happened while an agent streamed its answer.

    type is 'text' (a piece of the answer), 'tool_call' (a tool is about to run), 'tool_result'
    (it ran), or 'done' (the run is over; response is the full AgentResponse).
    """

    type: str
    text: str = ""
    toolCall: ToolCall | None = None
    toolResult: ToolResult | None = None
    response: Any = None

    def toDict(this) -> dict[str, Any]:
        if this.type == "text":
            return {"type": "text", "text": this.text}
        if this.type == "tool_call" and this.toolCall is not None:
            return {"type": "tool_call", "tool": this.toolCall.name, "arguments": this.toolCall.arguments}
        if this.type == "tool_result" and this.toolResult is not None:
            return {"type": "tool_result", "tool": this.toolResult.name, "isError": this.toolResult.isError}
        if this.type == "done" and this.response is not None:
            return {"type": "done", "text": this.response.text, "data": this.response.data,
                    "usage": this.response.usage.toDict()}
        return {"type": this.type}
