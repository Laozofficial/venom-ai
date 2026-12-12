"""Google Gemini, through Google's official Python SDK: pip install venom-ai[gemini].

    'gemini': {'driver': 'gemini', 'key': env('GEMINI_API_KEY'), 'model': env('GEMINI_MODEL')},
"""

from __future__ import annotations

import base64
import uuid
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

STOP_REASONS = {"STOP": STOP_END, "MAX_TOKENS": STOP_LENGTH, "SAFETY": STOP_REFUSAL, "RECITATION": STOP_REFUSAL,
                "BLOCKLIST": STOP_REFUSAL, "PROHIBITED_CONTENT": STOP_REFUSAL, "SPII": STOP_REFUSAL, "MODEL_ARMOR": STOP_REFUSAL}

# Gemini does not always number its tool calls. A call it left unnumbered gets an id that starts
# with this, which is never sent back to Gemini.
OWN_ID = "venom_"


class GeminiProvider(Provider):
    """config keys: key, model, base_url, timeout (seconds), max_tokens."""

    name = "gemini"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        super().__init__(config)
        this._client = client

    def defaultModel(this) -> str:
        model = this.config.get("model")
        if not model:
            raise ConfigurationError("No Gemini model is set. Add GEMINI_MODEL to your .env file, or set model on the agent.")
        return str(model)

    def client(this) -> Any:
        if this._client is None:
            try:
                from google import genai
            except ImportError as error:
                raise ConfigurationError(
                    "The Gemini driver needs Google's package. Install it with: pip install venom-ai[gemini]") from error
            options: dict[str, Any] = {}
            if this.config.get("key"):
                options["api_key"] = this.config["key"]
            httpOptions: dict[str, Any] = {}
            if this.config.get("base_url"):
                httpOptions["base_url"] = this.config["base_url"]
            if this.config.get("timeout") is not None:
                httpOptions["timeout"] = int(float(this.config["timeout"]) * 1000)  # the SDK counts in milliseconds
            if httpOptions:
                options["http_options"] = httpOptions
            this._client = genai.Client(**options)
        return this._client

    # Requests -----------------------------------------------------------------------------------

    def send(this, request: ProviderRequest) -> ProviderResponse:
        try:
            answer = this.client().models.generate_content(**this.arguments(request))
        except Exception as error:
            raise this.translate(error) from error
        return this.response([answer])

    def stream(this, request: ProviderRequest) -> Iterator[str | ProviderResponse]:
        chunks: list[Any] = []
        try:
            for chunk in this.client().models.generate_content_stream(**this.arguments(request)):
                chunks.append(chunk)
                for part in _parts(chunk):
                    if getattr(part, "text", None) and not getattr(part, "thought", None):
                        yield part.text
        except Exception as error:
            raise this.translate(error) from error
        yield this.response(chunks)

    def arguments(this, request: ProviderRequest) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if request.instructions:
            config["system_instruction"] = request.instructions
        maxTokens = request.maxTokens or this.config.get("max_tokens")
        if maxTokens:
            config["max_output_tokens"] = int(maxTokens)
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.tools:
            config["tools"] = [{"function_declarations": [
                {"name": tool.toolName(), "description": tool.toolDescription(), "parameters_json_schema": tool.toolParameters()}
                for tool in request.tools]}]
        if request.schema:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = request.schema
        if request.effort:
            config["thinking_config"] = {"thinking_level": str(request.effort).upper()}
        config.update(request.options)
        return {"model": request.model or this.defaultModel(),
                "contents": [_typed("Content", content) for content in this.messages(request.messages)],
                "config": _typed("GenerateContentConfig", config)}

    def messages(this, messages: list[Message]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            if message.role == TOOL:
                # Every result of one turn goes back in a single message
                parts = []
                for result in message.toolResults:
                    answer: dict[str, Any] = {"name": result.name, "response": {"error" if result.isError else "output": result.content}}
                    if not result.callId.startswith(OWN_ID):
                        answer["id"] = result.callId
                    parts.append({"function_response": answer})
                converted.append({"role": "user", "parts": parts})
            elif message.role == ASSISTANT:
                if message.provider == this.name and message.raw:
                    # Gemini's own parts go back exactly as they came: it checks the signatures on them
                    converted.append({"role": "model", "parts": [_restored(part) for part in message.raw]})
                    continue
                parts = [{"text": message.text}] if message.text else []
                for call in message.toolCalls:
                    asked: dict[str, Any] = {"name": call.name, "args": call.arguments}
                    if not call.id.startswith(OWN_ID):
                        asked["id"] = call.id
                    parts.append({"function_call": asked})
                if parts:
                    converted.append({"role": "model", "parts": parts})
            else:
                parts = [{"text": message.text or "See the attached image."}] if (message.text or message.images) else [{"text": ""}]
                for image in message.images:
                    if image.url:
                        parts.append({"file_data": {"file_uri": image.url, "mime_type": image.mediaType}})
                    else:
                        parts.append({"inline_data": {"mime_type": image.mediaType, "data": base64.b64decode(image.data)}})
                converted.append({"role": "user", "parts": parts})
        return converted

    # Responses ----------------------------------------------------------------------------------

    def response(this, chunks: list[Any]) -> ProviderResponse:
        """One answer from what Gemini sent: a single response, or the pieces of a stream."""
        text: list[str] = []
        calls: list[ToolCall] = []
        raw: list[Any] = []
        finishReason, usage, model, blocked = None, None, "", None
        for chunk in chunks:
            usage = getattr(chunk, "usage_metadata", None) or usage
            model = getattr(chunk, "model_version", None) or model
            blocked = getattr(getattr(chunk, "prompt_feedback", None), "block_reason", None) or blocked
            candidates = getattr(chunk, "candidates", None) or []
            if candidates:
                finishReason = getattr(candidates[0], "finish_reason", None) or finishReason
            for part in _parts(chunk):
                call = getattr(part, "function_call", None)
                if call is not None:
                    calls.append(ToolCall(getattr(call, "id", None) or OWN_ID + uuid.uuid4().hex[:12], call.name, dict(call.args or {})))
                elif getattr(part, "text", None) and not getattr(part, "thought", None):
                    text.append(part.text)
                raw.append(_plainPart(part))
        reason = str(getattr(finishReason, "value", finishReason) or "STOP")
        stopReason = STOP_REASONS.get(reason, STOP_END)
        refusal = None
        if blocked:
            stopReason, refusal = STOP_REFUSAL, f"Gemini blocked the request: {getattr(blocked, 'value', blocked)}."
        elif stopReason == STOP_REFUSAL:
            refusal = f"Gemini stopped the answer: {reason}."
        elif calls:
            stopReason = STOP_TOOLS
        cached = _count(usage, "cached_content_token_count")
        return ProviderResponse(
            text="".join(text), toolCalls=calls, stopReason=stopReason, model=model or "", provider=this.name, raw=raw, refusal=refusal,
            usage=Usage(inputTokens=max(_count(usage, "prompt_token_count") - cached, 0),
                        outputTokens=_count(usage, "candidates_token_count") + _count(usage, "thoughts_token_count"),
                        cacheReadTokens=cached))

    def translate(this, error: Exception) -> Exception:
        try:
            from google.genai import errors
        except ImportError:
            return error if isinstance(error, ProviderError) else ProviderError(str(error), provider=this.name)
        if isinstance(error, errors.APIError):
            status = getattr(error, "code", None)
            words = getattr(error, "message", None) or str(error)
            if status == 429:
                return RateLimited(f"Gemini is limiting requests: {words}", provider=this.name, retryAfter=_retryAfter(error))
            if status in (401, 403) or (status == 400 and "api key" in words.lower()):
                return ConfigurationError("Gemini rejected the API key. Check GEMINI_API_KEY in your .env file.")
            return ProviderError(f"Gemini answered with an error ({status}): {words}", provider=this.name, status=status,
                                 retryable=bool(status and status >= 500))
        if type(error).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2"):
            return ProviderError(f"Could not reach Gemini: {error}", provider=this.name, retryable=True)
        return error


def _typed(name: str, value: dict[str, Any]) -> Any:
    """A dict as the SDK's own type, so the SDK writes it on the wire its own way. Without the
    SDK (a stand-in client in a test) the dict is passed as it is."""
    try:
        from google.genai import types
    except ImportError:
        return value
    return getattr(types, name).model_validate(value)


def _parts(chunk: Any) -> list[Any]:
    candidates = getattr(chunk, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    return list(getattr(content, "parts", None) or [])


def _plainPart(part: Any) -> Any:
    dump = getattr(part, "model_dump", None)
    return dump(mode="json", exclude_none=True) if callable(dump) else part


def _restored(part: Any) -> Any:
    """A part kept as JSON, ready to go back: the SDK reads a thought signature, and the bytes
    of an inline file, as bytes, and JSON kept them as base64 text."""
    if not isinstance(part, dict):
        return part
    part = dict(part)
    if isinstance(part.get("thought_signature"), str):
        part["thought_signature"] = base64.b64decode(part["thought_signature"])
    inline = part.get("inline_data")
    if isinstance(inline, dict) and isinstance(inline.get("data"), str):
        part["inline_data"] = {**inline, "data": base64.b64decode(inline["data"])}
    return part


def _count(usage: Any, name: str) -> int:
    return int(getattr(usage, name, 0) or 0) if usage is not None else 0


def _retryAfter(error: Any) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
