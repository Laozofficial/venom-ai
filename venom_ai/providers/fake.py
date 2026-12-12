"""A provider that answers from a script, for tests. No test should ever call a real model.

    Ai.fake(['Hello!'])                                  one text answer
    Ai.fake([ToolCall('1', 'orderStatus', {...}), 'Your order has shipped.'])
    Ai.fake([{'sentiment': 'positive'}])                 a structured answer
    Ai.fake(lambda request: 'You said: ' + request.messages[-1].text)
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

from venom_ai.messages import STOP_END, STOP_TOOLS, ProviderRequest, ProviderResponse, ToolCall, Usage
from venom_ai.providers.base import Provider


class FakeProvider(Provider):
    name = "fake"

    def __init__(this, answers: Any = None, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        this.answers = answers if callable(answers) else list(answers or [])
        this.requests: list[ProviderRequest] = []

    def defaultModel(this) -> str:
        return str(this.config.get("model") or "fake-model")

    def send(this, request: ProviderRequest) -> ProviderResponse:
        this.requests.append(request)
        return this.asResponse(this.nextAnswer(request), request)

    def stream(this, request: ProviderRequest) -> Iterator[str | ProviderResponse]:
        response = this.send(request)
        # In pieces, so code that reads a stream is exercised the way a real one would
        words = response.text.split(" ") if response.text else []
        for position, word in enumerate(words):
            yield word if position == len(words) - 1 else word + " "
        yield response

    def nextAnswer(this, request: ProviderRequest) -> Any:
        if callable(this.answers):
            return this.answers(request)
        if not this.answers:
            # With no script left, a plain answer keeps a test going instead of raising halfway
            return "Fake answer."
        return this.answers.pop(0)

    def asResponse(this, answer: Any, request: ProviderRequest) -> ProviderResponse:
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, ProviderResponse):
            answer.provider = answer.provider or this.name
            return answer
        usage = Usage(inputTokens=10, outputTokens=5)
        model = request.model or this.defaultModel()
        if isinstance(answer, ToolCall):
            answer = [answer]
        if isinstance(answer, list) and answer and all(isinstance(item, ToolCall) for item in answer):
            return ProviderResponse(toolCalls=list(answer), stopReason=STOP_TOOLS, usage=usage, model=model, provider=this.name)
        if isinstance(answer, (dict, list)):
            answer = json.dumps(answer)
        return ProviderResponse(text=str(answer), stopReason=STOP_END, usage=usage, model=model, provider=this.name)

    # Assertions ---------------------------------------------------------------------------------

    def prompts(this) -> list[str]:
        """The text of the last user message of every request sent."""
        return [next((message.text for message in reversed(request.messages) if message.role == "user"), "")
                for request in this.requests]

    def assertSent(this, check: Callable[[ProviderRequest], bool] | None = None) -> None:
        matching = [request for request in this.requests if check is None or check(request)]
        assert matching, "No request was sent to the model." if check is None else "No request sent to the model matched."

    def assertNothingSent(this) -> None:
        assert not this.requests, f"{len(this.requests)} request(s) were sent to the model, none were expected."

    def assertSentCount(this, count: int) -> None:
        assert len(this.requests) == count, f"{len(this.requests)} request(s) were sent to the model, {count} expected."

    def assertPrompted(this, text: str) -> None:
        assert any(text in prompt for prompt in this.prompts()), \
            f"No prompt contained {text!r}. Prompts sent: {this.prompts()!r}"

    def assertToolResult(this, toolName: str, containing: str | None = None) -> None:
        """A tool ran and its result went back to the model."""
        results = [result for request in this.requests for message in request.messages
                   for result in message.toolResults if result.name == toolName]
        assert results, f"No result of the tool {toolName!r} was sent back to the model."
        if containing is not None:
            assert any(containing in result.content for result in results), \
                f"No result of {toolName!r} contained {containing!r}. Results: {[result.content for result in results]!r}"
