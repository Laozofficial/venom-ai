"""What every provider driver does: send one request, or stream one."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from venom_ai.messages import ProviderRequest, ProviderResponse


class Provider:
    """A model provider. A driver turns a ProviderRequest into the provider's own call and the
    answer back into a ProviderResponse, and raises ProviderError when the call fails."""

    name: str = ""

    def __init__(this, config: dict[str, Any] | None = None) -> None:
        this.config = dict(config or {})

    def defaultModel(this) -> str:
        return str(this.config.get("model") or "")

    def send(this, request: ProviderRequest) -> ProviderResponse:
        raise NotImplementedError

    def stream(this, request: ProviderRequest) -> Iterator[str | ProviderResponse]:
        """Yield pieces of text as they arrive, then the full ProviderResponse last. A driver
        that cannot stream answers in one piece."""
        response = this.send(request)
        if response.text:
            yield response.text
        yield response
