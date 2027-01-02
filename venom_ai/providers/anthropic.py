"""Claude, through Anthropic's official Python SDK: pip install venom-ai[anthropic]."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from typing import Any

from venom_ai.exceptions import ConfigurationError, ProviderError, RateLimited
from venom_ai.messages import (
    ASSISTANT,
    STOP_END,
    STOP_LENGTH,
    STOP_PAUSE,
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

DEFAULT_MODEL = "claude-opus-5-5"
STOP_REASONS = {"end_turn": STOP_END, "stop_sequence": STOP_END, "tool_use": STOP_TOOLS, "max_tokens": STOP_LENGTH,
                "refusal": STOP_REFUSAL, "pause_turn": STOP_PAUSE}
# Models that can hand a declined request to another model inside the same call
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MODELS_WITH_FALLBACK = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
# Models that refuse their own earlier reasoning once anything sent before it has changed. An agent
# changes it all the time: earlier tool results are marked as earlier, old messages are trimmed,
# working memory is part of the instructions. These models are told to leave such reasoning out.
REASONING_BETA = "thinking-binding-controls-2026-08-01"
MODELS_THAT_CHECK_REASONING = ("claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1", "claude-opus-5-6",
                               "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5")


class AnthropicProvider(Provider):
    """config keys: key, model, base_url, timeout, max_retries, max_tokens, refusal_fallback,
    drop_outdated_reasoning.

    refusal_fallback (on by default) lets Anthropic re-run a request another of its models can
    serve when the first one declines it. Set it to False to turn that off.

    drop_outdated_reasoning (on by default) asks Claude to leave out earlier reasoning that no
    longer fits the conversation instead of refusing the request. Set it to False for a gateway
    that does not accept Anthropic's beta features; the request is then sent again without the
    reasoning when it is refused.
    """

    name = "anthropic"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        super().__init__(config)
        this._client = client

    def defaultModel(this) -> str:
        return str(this.config.get("model") or DEFAULT_MODEL)

    def client(this) -> Any:
        if this._client is None:
            try:
                import anthropic
            except ImportError as error:
                raise ConfigurationError(
                    "The Claude driver needs Anthropic's package. Install it with: pip install venom-ai[anthropic]") from error
            options: dict[str, Any] = {}
            if this.config.get("key"):
                options["api_key"] = this.config["key"]
            if this.config.get("base_url"):
                options["base_url"] = this.config["base_url"]
            if this.config.get("timeout") is not None:
                options["timeout"] = float(this.config["timeout"])
            if this.config.get("max_retries") is not None:
                options["max_retries"] = int(this.config["max_retries"])
            this._client = anthropic.Anthropic(**options)
        return this._client

    # Requests -----------------------------------------------------------------------------------

    def send(this, request: ProviderRequest) -> ProviderResponse:
        arguments = this.arguments(request, streaming=False)
        try:
            try:
                message = this.endpoint(arguments).create(**arguments)
            except Exception as error:
                if not _reasoningIsOutdated(error):
                    raise
                arguments["messages"] = _withoutReasoning(arguments["messages"])
                message = this.endpoint(arguments).create(**arguments)
        except Exception as error:
            raise this.translate(error) from error
        return this.response(message)

    def stream(this, request: ProviderRequest) -> Iterator[str | ProviderResponse]:
        arguments = this.arguments(request, streaming=True)
        try:
            try:
                message = yield from this.streamText(arguments)
            except Exception as error:
                # Claude refuses outdated reasoning before it writes anything, so no text is repeated
                if not _reasoningIsOutdated(error):
                    raise
                arguments["messages"] = _withoutReasoning(arguments["messages"])
                message = yield from this.streamText(arguments)
        except Exception as error:
            raise this.translate(error) from error
        yield this.response(message)

    def streamText(this, arguments: dict[str, Any]) -> Generator[str, None, Any]:
        """Yields the text as it is written and returns the finished message."""
        with this.endpoint(arguments).stream(**arguments) as events:
            for event in events:
                if getattr(event, "type", "") == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                    yield event.delta.text
            return events.get_final_message()

    def endpoint(this, arguments: dict[str, Any]) -> Any:
        """The beta messages endpoint when the request uses a beta feature, the regular one otherwise."""
        client = this.client()
        return client.beta.messages if arguments.get("betas") else client.messages

    def arguments(this, request: ProviderRequest, *, streaming: bool) -> dict[str, Any]:
        model = request.model or this.defaultModel()
        # Room to finish: a low limit cuts an answer off mid-thought. Streaming can afford more,
        # because a long streamed answer does not run into a request timeout.
        maxTokens = request.maxTokens or this.config.get("max_tokens") or (64000 if streaming else 16000)
        arguments: dict[str, Any] = {"model": model, "max_tokens": int(maxTokens), "messages": this.messages(request.messages)}
        if request.instructions:
            arguments["system"] = request.instructions
        if request.tools:
            arguments["tools"] = [this.toolDefinition(tool, streaming=streaming) for tool in request.tools]
        outputConfig: dict[str, Any] = {}
        if request.effort:
            outputConfig["effort"] = request.effort
        if request.schema:
            outputConfig["format"] = {"type": "json_schema", "schema": request.schema}
        if outputConfig:
            arguments["output_config"] = outputConfig
        if request.temperature is not None:
            arguments["temperature"] = request.temperature
        if this.config.get("refusal_fallback", True) and model in MODELS_WITH_FALLBACK:
            arguments["betas"] = [FALLBACK_BETA]
            arguments["fallbacks"] = "default"
        for key, value in request.options.items():
            if key == "betas":
                arguments["betas"] = [*arguments.get("betas", []), *value]
            else:
                arguments[key] = value
        thinking = arguments.get("thinking", {"type": "adaptive"})
        if (this.config.get("drop_outdated_reasoning", True) and model in MODELS_THAT_CHECK_REASONING
                and thinking.get("type") == "adaptive" and "block_binding" not in thinking):
            arguments["thinking"] = {**thinking, "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
            arguments["betas"] = [*arguments.get("betas", []), REASONING_BETA]
        return arguments

    def toolDefinition(this, tool: Any, *, streaming: bool) -> dict[str, Any]:
        definition = {"name": tool.toolName(), "description": tool.toolDescription(), "input_schema": tool.toolParameters()}
        if streaming and this.config.get("eager_tool_streaming", True):
            # Large tool arguments arrive as they are written. The arguments are checked against
            # the tool's schema before the tool runs, so a cut-off call is caught there.
            definition["eager_input_streaming"] = True
        return definition

    def messages(this, messages: list[Message]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            if message.role == TOOL:
                # Every result of one turn goes back in a single message
                converted.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": result.callId, "content": result.content,
                     **({"is_error": True} if result.isError else {})}
                    for result in message.toolResults]})
            elif message.role == ASSISTANT:
                if message.provider == this.name and message.raw:
                    # Claude's own blocks, reasoning included, go back exactly as they came
                    converted.append({"role": "assistant", "content": message.raw})
                    continue
                blocks: list[dict[str, Any]] = []
                if message.text:
                    blocks.append({"type": "text", "text": message.text})
                for call in message.toolCalls:
                    blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
                if blocks:
                    converted.append({"role": "assistant", "content": blocks})
            elif message.images:
                blocks = [{"type": "image", "source": {"type": "url", "url": image.url} if image.url else
                           {"type": "base64", "media_type": image.mediaType, "data": image.data}} for image in message.images]
                converted.append({"role": "user", "content": [*blocks, {"type": "text", "text": message.text or "See the attached image."}]})
            else:
                converted.append({"role": "user", "content": message.text})
        return converted

    # Responses ----------------------------------------------------------------------------------

    def response(this, message: Any) -> ProviderResponse:
        text: list[str] = []
        calls: list[ToolCall] = []
        raw: list[Any] = []
        for block in getattr(message, "content", None) or []:
            kind = getattr(block, "type", "")
            if kind == "text":
                text.append(block.text)
            elif kind == "tool_use":
                calls.append(ToolCall(block.id, block.name, dict(block.input or {})))
            raw.append(_plainBlock(block))
        stopReason = STOP_REASONS.get(getattr(message, "stop_reason", None) or "end_turn", STOP_END)
        refusal = None
        if stopReason == STOP_REFUSAL:
            details = getattr(message, "stop_details", None)
            refusal = getattr(details, "explanation", None) or getattr(details, "category", None) or "The model declined the request."
        usage = getattr(message, "usage", None)
        return ProviderResponse(
            text="".join(text), toolCalls=calls, stopReason=stopReason, model=getattr(message, "model", "") or "",
            provider=this.name, raw=raw, refusal=refusal,
            usage=Usage(inputTokens=_count(usage, "input_tokens"), outputTokens=_count(usage, "output_tokens"),
                        cacheReadTokens=_count(usage, "cache_read_input_tokens"),
                        cacheWriteTokens=_count(usage, "cache_creation_input_tokens")))

    def translate(this, error: Exception) -> Exception:
        """An SDK error as a venom-ai error, most specific first. The SDK has already retried
        what could be retried, so anything arriving here is final for this provider."""
        try:
            import anthropic
        except ImportError:
            return error if isinstance(error, ProviderError) else ProviderError(str(error), provider=this.name)
        if isinstance(error, anthropic.RateLimitError):
            return RateLimited(f"Claude is limiting requests: {error}", provider=this.name, retryAfter=_retryAfter(error))
        if isinstance(error, anthropic.APIConnectionError):
            return ProviderError(f"Could not reach Claude: {error}", provider=this.name, retryable=True)
        if isinstance(error, anthropic.AuthenticationError):
            return ConfigurationError("Claude rejected the API key. Check ANTHROPIC_API_KEY in your .env file.")
        if isinstance(error, anthropic.APIStatusError):
            status = getattr(error, "status_code", None)
            return ProviderError(f"Claude answered with an error ({status}): {error}", provider=this.name, status=status,
                                 retryable=bool(status and status >= 500))
        return error


def _plainBlock(block: Any) -> Any:
    dump = getattr(block, "model_dump", None)
    return dump(mode="json", exclude_none=True) if callable(dump) else block


def _reasoningIsOutdated(error: Exception) -> bool:
    return getattr(error, "status_code", None) == 400 and "bound to a different conversation" in str(error)


def _withoutReasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same conversation without Claude's reasoning blocks. What was said and done stays."""
    kept: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "assistant":
            blocks = [block for block in message["content"] if block.get("type") not in ("thinking", "redacted_thinking")]
            if not blocks:
                continue
            message = {**message, "content": blocks}
        kept.append(message)
    return kept


def _count(usage: Any, name: str) -> int:
    return int(getattr(usage, name, 0) or 0) if usage is not None else 0


def _retryAfter(error: Any) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
