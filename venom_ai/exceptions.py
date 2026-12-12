"""Everything venom-ai raises. Each one says what went wrong and what to do about it."""

from __future__ import annotations

from typing import Any


class AiError(Exception):
    """The parent of every venom-ai error."""


class ConfigurationError(AiError):
    """A provider is not set up: no key, no such provider, or its package is not installed."""


class ProviderError(AiError):
    """The model provider answered with an error, or could not be reached.

    retryable is True when another try, or another provider, may work: rate limits, overload,
    timeouts and connection failures. A bad request or a wrong key is not retryable.
    """

    def __init__(this, message: str, *, provider: str = "", status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        this.provider = provider
        this.status = status
        this.retryable = retryable


class RateLimited(ProviderError):
    """The provider is limiting requests. retryAfter is in seconds when the provider said."""

    def __init__(this, message: str, *, provider: str = "", retryAfter: float | None = None) -> None:
        super().__init__(message, provider=provider, status=429, retryable=True)
        this.retryAfter = retryAfter


class ModelRefused(AiError):
    """The model declined the request. response holds what it returned."""

    def __init__(this, message: str, response: Any = None) -> None:
        super().__init__(message)
        this.response = response


class MaxStepsExceeded(AiError):
    """The agent was still calling tools when it reached its step limit. response holds the
    work so far, so nothing is lost: raise maxSteps, or give the agent fewer or broader tools."""

    def __init__(this, message: str, response: Any = None) -> None:
        super().__init__(message)
        this.response = response


class StructuredOutputError(AiError):
    """The model's answer did not match the schema, even after being asked to correct it."""

    def __init__(this, message: str, *, text: str = "", errors: list[str] | None = None) -> None:
        super().__init__(message)
        this.text = text
        this.errors = errors or []


class ToolError(AiError):
    """Raise this inside a tool to tell the model, in words, why the call failed. The message
    goes back to the model as the tool's result, so it can try again or explain to the user."""


class StrayRequest(AiError):
    """A real provider was about to be called while Ai.preventStrayRequests() is on."""
