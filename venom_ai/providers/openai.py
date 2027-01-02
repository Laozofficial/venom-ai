"""OpenAI, through its official Python SDK: pip install venom-ai[openai].

It speaks the Chat Completions API, which many other servers also speak. Point base_url at one
of them (a local model server, for example) and the same driver works there.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from venom_ai.exceptions import ConfigurationError, ProviderError, RateLimited
from venom_ai.messages import (
    ASSISTANT,
    STOP_END,
    STOP_LENGTH,
    STOP_REFUSAL,
    STOP_TOOLS,
    TOOL,
    Message,
    ProviderRequest,
    ProviderResponse,
    ToolCall,
    Usage,
)
from venom_ai.providers.base import Provider

STOP_REASONS = {"stop": STOP_END, "tool_calls": STOP_TOOLS, "function_call": STOP_TOOLS, "length": STOP_LENGTH,
                "content_filter": STOP_REFUSAL}


class OpenAiProvider(Provider):
    """config keys: key, model, base_url, organization, timeout, max_retries, max_tokens."""

    name = "openai"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        super().__init__(config)
        this._client = client

    def defaultModel(this) -> str:
        model = this.config.get("model")
        if not model:
            raise ConfigurationError("No OpenAI model is set. Add OPENAI_MODEL to your .env file, or set model on the agent.")
        return str(model)

    def client(this) -> Any:
        if this._client is None:
            try:
                import openai
            except ImportError as error:
                raise ConfigurationError(
                    "The OpenAI driver needs OpenAI's package. Install it with: pip install venom-ai[openai]") from error
            options: dict[str, Any] = {}
            for option, key in (("api_key", "key"), ("base_url", "base_url"), ("organization", "organization")):
                if this.config.get(key):
                    options[option] = this.config[key]
            if this.config.get("timeout") is not None:
                options["timeout"] = float(this.config["timeout"])
            if this.config.get("max_retries") is not None:
                options["max_retries"] = int(this.config["max_retries"])
            this._client = openai.OpenAI(**options)
        return this._client

    # Requests -----------------------------------------------------------------------------------

    def send(this, request: ProviderRequest) -> ProviderResponse:
        try:
            completion = this.client().chat.completions.create(**this.arguments(request))
        except Exception as error:
            raise this.translate(error) from error
        choice = completion.choices[0]
        message = choice.message
        calls = [ToolCall(call.id, call.function.name, _arguments(call.function.arguments))
                 for call in (getattr(message, "tool_calls", None) or [])]
        return this.response(getattr(message, "content", None) or "", calls, choice.finish_reason,
                             getattr(message, "refusal", None), getattr(completion, "usage", None),
                             getattr(completion, "model", ""))

    def stream(this, request: ProviderRequest) -> Iterator[str | ProviderResponse]:
        arguments = this.streamArguments(request)
        text: list[str] = []
        partialCalls: dict[int, dict[str, str]] = {}
        finishReason, refusal, usage, model = None, None, None, ""
        try:
            for chunk in this.client().chat.completions.create(**arguments):
                usage = getattr(chunk, "usage", None) or usage
                model = getattr(chunk, "model", "") or model
                if not getattr(chunk, "choices", None):
                    continue
                choice = chunk.choices[0]
                finishReason = choice.finish_reason or finishReason
                delta = choice.delta
                if getattr(delta, "content", None):
                    text.append(delta.content)
                    yield delta.content
                if getattr(delta, "refusal", None):
                    refusal = (refusal or "") + delta.refusal
                # A tool call arrives in pieces: its id and name first, then its arguments
                for piece in getattr(delta, "tool_calls", None) or []:
                    partial = partialCalls.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                    partial["id"] = getattr(piece, "id", None) or partial["id"]
                    function = getattr(piece, "function", None)
                    partial["name"] = getattr(function, "name", None) or partial["name"]
                    partial["arguments"] += getattr(function, "arguments", None) or ""
        except Exception as error:
            raise this.translate(error) from error
        calls = [ToolCall(partial["id"], partial["name"], _arguments(partial["arguments"]))
                 for _index, partial in sorted(partialCalls.items())]
        yield this.response("".join(text), calls, finishReason, refusal, usage, model)

    def streamArguments(this, request: ProviderRequest) -> dict[str, Any]:
        """The arguments of a streamed call: the usual ones, and a request for the token counts."""
        return {**this.arguments(request), "stream": True, "stream_options": {"include_usage": True}}

    def arguments(this, request: ProviderRequest) -> dict[str, Any]:
        arguments: dict[str, Any] = {"model": request.model or this.defaultModel(),
                                     "messages": this.messages(request.instructions, request.messages)}
        maxTokens = request.maxTokens or this.config.get("max_tokens")
        if maxTokens:
            arguments["max_completion_tokens"] = int(maxTokens)
        if request.tools:
            arguments["tools"] = [{"type": "function", "function": {
                "name": tool.toolName(), "description": tool.toolDescription(), "parameters": tool.toolParameters()}}
                for tool in request.tools]
        if request.schema:
            arguments["response_format"] = {"type": "json_schema",
                                            "json_schema": {"name": "answer", "schema": request.schema, "strict": True}}
        if request.temperature is not None:
            arguments["temperature"] = request.temperature
        if request.effort:
            arguments["reasoning_effort"] = request.effort
        arguments.update(request.options)
        return arguments

    def messages(this, instructions: str, messages: list[Message]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        if instructions:
            converted.append({"role": "system", "content": instructions})
        for message in messages:
            if message.role == TOOL:
                for result in message.toolResults:
                    converted.append({"role": "tool", "tool_call_id": result.callId, "content": result.content})
            elif message.role == ASSISTANT:
                entry: dict[str, Any] = {"role": "assistant", "content": message.text or None}
                if message.toolCalls:
                    entry["tool_calls"] = [{"id": call.id, "type": "function", "function": {
                        "name": call.name, "arguments": json.dumps(call.arguments)}} for call in message.toolCalls]
                if entry["content"] is not None or message.toolCalls:
                    converted.append(entry)
            elif message.images:
                converted.append({"role": "user", "content": [
                    {"type": "text", "text": message.text or "See the attached image."},
                    *({"type": "image_url", "image_url": {"url": image.dataUrl()}} for image in message.images)]})
            else:
                converted.append({"role": "user", "content": message.text})
        return converted

    # Responses ----------------------------------------------------------------------------------

    def response(this, text: str, calls: list[ToolCall], finishReason: Any, refusal: Any, usage: Any, model: str) -> ProviderResponse:
        stopReason = STOP_REASONS.get(finishReason or "stop", STOP_END)
        if calls:
            stopReason = STOP_TOOLS
        if refusal:
            stopReason = STOP_REFUSAL
        elif stopReason == STOP_REFUSAL:
            refusal = "The provider's content filter stopped the answer."
        cached = int(getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
        return ProviderResponse(
            text=text, toolCalls=calls, stopReason=stopReason, model=model or "", provider=this.name, refusal=refusal,
            usage=Usage(inputTokens=max(int(getattr(usage, "prompt_tokens", 0) or 0) - cached, 0),
                        outputTokens=int(getattr(usage, "completion_tokens", 0) or 0), cacheReadTokens=cached))

    def translate(this, error: Exception) -> Exception:
        try:
            import openai
        except ImportError:
            return error if isinstance(error, ProviderError) else ProviderError(str(error), provider=this.name)
        if isinstance(error, openai.RateLimitError):
            if getattr(error, "code", None) == "insufficient_quota" or "no credits" in str(error).lower():
                # OpenAI answers this with the same status as a rate limit, but waiting does not help
                return ProviderError("The OpenAI account has no credits left. Add some under Billing at platform.openai.com. "
                                     f"OpenAI said: {error}", provider=this.name, status=429)
            return RateLimited(f"OpenAI is limiting requests: {error}", provider=this.name)
        if isinstance(error, openai.APIConnectionError):
            return ProviderError(f"Could not reach OpenAI: {error}", provider=this.name, retryable=True)
        if isinstance(error, openai.AuthenticationError):
            return ConfigurationError("OpenAI rejected the API key. Check OPENAI_API_KEY in your .env file.")
        if isinstance(error, openai.APIStatusError):
            status = getattr(error, "status_code", None)
            return ProviderError(f"OpenAI answered with an error ({status}): {error}", provider=this.name, status=status,
                                 retryable=bool(status and status >= 500))
        return error


def _arguments(text: str | None) -> dict[str, Any]:
    """A tool call's arguments arrive as JSON text. Text that is cut off or not an object becomes
    a marker the tool's own check rejects, so the model is told and can call again."""
    try:
        parsed = json.loads(text or "{}")
    except ValueError:
        return {"__invalid_arguments__": text or ""}
    return parsed if isinstance(parsed, dict) else {"__invalid_arguments__": text or ""}
