"""The drivers, against stand-ins for each provider's SDK client. No network, no real model."""
import json
from types import SimpleNamespace as Fake

import sys

import pytest

from venom_ai import ConfigurationError, Message, ProviderRequest, RateLimited, ToolCall, ToolResult, tool
from venom_ai.providers.anthropic import AnthropicProvider
from venom_ai.providers.openai import OpenAiProvider
from venom_ai.tools import asTool


@tool
def orderStatus(orderNumber: str, detailed: bool = False) -> str:
    """Look up where an order is.

    orderNumber: The number printed on the receipt.
    """
    return "shipped"


CONVERSATION = [
    Message.user("Where is order 1042?"),
    Message.assistant("Let me check.", [ToolCall("call_1", "orderStatus", {"orderNumber": "1042"})]),
    Message.tool([ToolResult("call_1", "orderStatus", "shipped"), ToolResult("call_2", "orderStatus", "no such order", isError=True)]),
]


class Block(Fake):
    """A content block the way the SDK hands it over: attributes, plus model_dump()."""

    def model_dump(this, mode="python", exclude_none=False):
        return dict(vars(this))


# Claude ----------------------------------------------------------------------------------------------

class ClaudeMessages:
    def __init__(this, message, events=()):
        this.message, this.events, this.calls = message, list(events), []

    def create(this, **arguments):
        this.calls.append(arguments)
        return this.message

    def stream(this, **arguments):
        this.calls.append(arguments)
        outer = this

        class Stream:
            def __enter__(this):
                return this

            def __exit__(this, *exception):
                return False

            def __iter__(this):
                return iter(outer.events)

            def get_final_message(this):
                return outer.message

        return Stream()


def claudeClient(message, events=()):
    regular, beta = ClaudeMessages(message, events), ClaudeMessages(message, events)
    return Fake(messages=regular, beta=Fake(messages=beta))


def claudeMessage(content, stop="end_turn", **extra):
    return Fake(content=content, stop_reason=stop, model="claude-opus-5-5",
                usage=Fake(input_tokens=100, output_tokens=20, cache_read_input_tokens=40, cache_creation_input_tokens=5), **extra)


def test_claude_request_shape():
    client = claudeClient(claudeMessage([Block(type="text", text="Hi")]))
    provider = AnthropicProvider({"model": "claude-opus-5-5"}, client=client)
    provider.send(ProviderRequest(model="", messages=CONVERSATION, instructions="Be brief.", tools=[asTool(orderStatus)],
                                  schema={"type": "object"}, effort="low", options={"betas": ["another-beta"], "metadata": {"user_id": "7"}}))
    sent = client.beta.messages.calls[0]
    assert client.messages.calls == []
    assert sent["model"] == "claude-opus-5-5" and sent["max_tokens"] == 16000 and sent["system"] == "Be brief."
    assert "temperature" not in sent
    assert sent["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert sent["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01", "another-beta", "thinking-binding-controls-2026-08-01"]
    assert sent["metadata"] == {"user_id": "7"}
    assert sent["tools"] == [{"name": "orderStatus", "description": "Look up where an order is.", "input_schema": {
        "type": "object", "required": ["orderNumber"], "additionalProperties": False,
        "properties": {"orderNumber": {"type": "string", "description": "The number printed on the receipt."},
                       "detailed": {"type": "boolean"}}}}]
    assert sent["messages"] == [
        {"role": "user", "content": "Where is order 1042?"},
        {"role": "assistant", "content": [{"type": "text", "text": "Let me check."},
                                          {"type": "tool_use", "id": "call_1", "name": "orderStatus", "input": {"orderNumber": "1042"}}]},
        # Every result of the turn in one message, the failed one marked
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "shipped"},
                                     {"type": "tool_result", "tool_use_id": "call_2", "content": "no such order", "is_error": True}]},
    ]


def test_claude_uses_the_regular_endpoint_without_the_fallback():
    client = claudeClient(claudeMessage([Block(type="text", text="Hi")]))
    AnthropicProvider({"refusal_fallback": False, "drop_outdated_reasoning": False}, client=client).send(
        ProviderRequest(model="", messages=[Message.user("Hi")]))
    assert "betas" not in client.messages.calls[0] and client.beta.messages.calls == []
    # An older model that does not take the fallback parameter is not sent it
    AnthropicProvider({}, client=client).send(ProviderRequest(model="claude-haiku-4-5", messages=[Message.user("Hi")]))
    assert "fallbacks" not in client.messages.calls[1]


def test_claude_response_and_replay_of_its_own_blocks():
    thinking = Block(type="thinking", thinking="", signature="sig")
    use = Block(type="tool_use", id="toolu_1", name="orderStatus", input={"orderNumber": "1042"})
    client = claudeClient(claudeMessage([thinking, Block(type="text", text="Checking."), use], stop="tool_use"))
    provider = AnthropicProvider({}, client=client)
    response = provider.send(ProviderRequest(model="", messages=[Message.user("Where?")]))
    assert response.text == "Checking." and response.stopReason == "tools" and response.provider == "anthropic"
    assert response.toolCalls == [ToolCall("toolu_1", "orderStatus", {"orderNumber": "1042"})]
    assert (response.usage.inputTokens, response.usage.outputTokens, response.usage.cacheReadTokens, response.usage.cacheWriteTokens) == (100, 20, 40, 5)
    # Stored and sent again, the turn goes back exactly as Claude wrote it, reasoning block included
    stored = Message.fromDict(json.loads(json.dumps(response.toMessage().toDict())))
    replayed = provider.messages([Message.user("Where?"), stored])
    assert replayed[1] == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "toolu_1", "name": "orderStatus", "input": {"orderNumber": "1042"}}]}
    # Another provider gets the same turn in neutral terms, without Claude's blocks
    assert OpenAiProvider({"model": "m"}).messages("", [stored])[0]["tool_calls"][0]["function"]["name"] == "orderStatus"


def test_claude_stop_reasons():
    for stop, expected in (("end_turn", "end"), ("max_tokens", "length"), ("pause_turn", "pause"), ("stop_sequence", "end")):
        client = claudeClient(claudeMessage([Block(type="text", text="x")], stop=stop))
        assert AnthropicProvider({}, client=client).send(ProviderRequest(model="", messages=[Message.user("x")])).stopReason == expected
    refused = claudeMessage([], stop="refusal", stop_details=Fake(category="cyber", explanation="Declined for safety."))
    response = AnthropicProvider({}, client=claudeClient(refused)).send(ProviderRequest(model="", messages=[Message.user("x")]))
    assert response.stopReason == "refusal" and response.refusal == "Declined for safety."


def test_claude_streaming():
    events = [Fake(type="message_start"),
              Fake(type="content_block_delta", delta=Fake(type="thinking_delta", thinking="hmm")),
              Fake(type="content_block_delta", delta=Fake(type="text_delta", text="Hel")),
              Fake(type="content_block_delta", delta=Fake(type="input_json_delta", partial_json="{")),
              Fake(type="content_block_delta", delta=Fake(type="text_delta", text="lo"))]
    client = claudeClient(claudeMessage([Block(type="text", text="Hello")]), events)
    pieces = list(AnthropicProvider({}, client=client).stream(
        ProviderRequest(model="", messages=[Message.user("Hi")], tools=[asTool(orderStatus)])))
    assert pieces[:2] == ["Hel", "lo"] and pieces[2].text == "Hello"
    sent = client.beta.messages.calls[0]
    assert sent["max_tokens"] == 64000 and sent["tools"][0]["eager_input_streaming"] is True


def test_claude_is_told_to_leave_outdated_reasoning_out():
    provider = AnthropicProvider({"refusal_fallback": False}, client=claudeClient(None))

    def sent(model="claude-haiku-5-5", **options):
        return provider.arguments(ProviderRequest(model=model, messages=[Message.user("Hi")], options=options), streaming=False)

    dropping = {"prefix_mismatch_behavior": "drop_block"}
    assert sent()["thinking"] == {"type": "adaptive", "block_binding": dropping}
    assert sent()["betas"] == ["thinking-binding-controls-2026-08-01"]
    # The application's own thinking options are kept, and its own choice wins
    assert sent(thinking={"type": "adaptive", "display": "summarized"})["thinking"] == {
        "type": "adaptive", "display": "summarized", "block_binding": dropping}
    chosen = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    assert sent(thinking=chosen)["thinking"] == chosen
    # Claude does not take the setting with thinking off, and older models do not need it
    assert sent(thinking={"type": "disabled"})["thinking"] == {"type": "disabled"}
    assert "thinking" not in sent("claude-haiku-4-5") and "betas" not in sent("claude-haiku-4-5")
    provider.config["drop_outdated_reasoning"] = False
    assert "thinking" not in sent() and "betas" not in sent()


class OutdatedReasoning(Exception):
    status_code = 400

    def __str__(this):
        return "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation."


@pytest.mark.parametrize("streamed", [False, True])
def test_claude_is_asked_again_without_reasoning_it_refuses(streamed):
    class Refusing(ClaudeMessages):
        def refuseReasoning(this, arguments):
            if any(block["type"] == "thinking" for message in arguments["messages"] if message["role"] == "assistant"
                   for block in message["content"]):
                this.refused = arguments
                raise OutdatedReasoning

        def create(this, **arguments):
            this.refuseReasoning(arguments)
            return super().create(**arguments)

        def stream(this, **arguments):
            this.refuseReasoning(arguments)
            return super().stream(**arguments)

    events = [Fake(type="content_block_delta", delta=Fake(type="text_delta", text="Shipped"))]
    endpoint = Refusing(claudeMessage([Block(type="text", text="Shipped")]), events)
    provider = AnthropicProvider({}, client=Fake(messages=endpoint))
    use = {"type": "tool_use", "id": "toolu_1", "name": "orderStatus", "input": {}}
    earlier = [Message.fromDict({"role": "assistant", "text": "", "provider": "anthropic", "raw": raw}) for raw in (
        [{"type": "thinking", "thinking": "", "signature": "sig"}, use], [{"type": "thinking", "thinking": "", "signature": "sig"}])]
    request = ProviderRequest(model="an-unknown-model", messages=[Message.user("Where?"), *earlier, Message.user("And now?")])
    if streamed:
        pieces = list(provider.stream(request))
        assert pieces[0] == "Shipped" and pieces[1].text == "Shipped" and len(pieces) == 2
    else:
        assert provider.send(request).text == "Shipped"
    assert endpoint.refused and endpoint.calls[0]["messages"] == [
        {"role": "user", "content": "Where?"}, {"role": "assistant", "content": [use]}, {"role": "user", "content": "And now?"}]
    assert earlier[0].raw[0]["type"] == "thinking"   # what is stored is not changed


def test_claude_without_its_package_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)   # as if the package were not installed
    with pytest.raises(ConfigurationError, match=r"pip install venom-ai\[anthropic\]"):
        AnthropicProvider({}).client()


# OpenAI ----------------------------------------------------------------------------------------------

class Completions:
    def __init__(this, answer):
        this.answer, this.calls = answer, []

    def create(this, **arguments):
        this.calls.append(arguments)
        return this.answer


def openAiClient(answer):
    completions = Completions(answer)
    return Fake(chat=Fake(completions=completions)), completions


def test_openai_request_shape():
    completion = Fake(model="m-1", usage=Fake(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=Fake(cached_tokens=40)),
                      choices=[Fake(finish_reason="stop", message=Fake(content="Hi", tool_calls=None, refusal=None))])
    client, completions = openAiClient(completion)
    provider = OpenAiProvider({"model": "m-1", "max_tokens": 900}, client=client)
    response = provider.send(ProviderRequest(model="", messages=CONVERSATION, instructions="Be brief.", tools=[asTool(orderStatus)],
                                             schema={"type": "object"}, temperature=0.2, effort="low"))
    sent = completions.calls[0]
    assert sent["model"] == "m-1" and sent["max_completion_tokens"] == 900 and sent["temperature"] == 0.2
    assert sent["reasoning_effort"] == "low"
    assert sent["response_format"] == {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}, "strict": True}}
    assert sent["tools"][0]["type"] == "function" and sent["tools"][0]["function"]["name"] == "orderStatus"
    assert sent["tools"][0]["function"]["parameters"]["required"] == ["orderNumber"]
    assert sent["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Where is order 1042?"},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "orderStatus", "arguments": '{"orderNumber": "1042"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "shipped"},
        {"role": "tool", "tool_call_id": "call_2", "content": "no such order"},
    ]
    assert response.text == "Hi" and response.stopReason == "end"
    assert (response.usage.inputTokens, response.usage.cacheReadTokens, response.usage.outputTokens) == (60, 40, 20)


def test_openai_tool_calls_and_cut_off_arguments():
    calls = [Fake(id="c1", function=Fake(name="orderStatus", arguments='{"orderNumber": "1042"}')),
             Fake(id="c2", function=Fake(name="orderStatus", arguments='{"orderNumber": "10'))]
    completion = Fake(model="m", usage=None, choices=[Fake(finish_reason="tool_calls", message=Fake(content=None, tool_calls=calls, refusal=None))])
    client, _ = openAiClient(completion)
    response = OpenAiProvider({"model": "m"}, client=client).send(ProviderRequest(model="", messages=[Message.user("x")]))
    assert response.stopReason == "tools" and response.toolCalls[0].arguments == {"orderNumber": "1042"}
    # Arguments that were cut off are not guessed at: the tool refuses them and the model is told
    result = asTool(orderStatus).run(response.toolCalls[1])
    assert result.isError and "not valid JSON" in result.content


def test_openai_refusal_and_content_filter():
    refused = Fake(model="m", usage=None, choices=[Fake(finish_reason="stop", message=Fake(content=None, tool_calls=None, refusal="I can't help with that."))])
    client, _ = openAiClient(refused)
    response = OpenAiProvider({"model": "m"}, client=client).send(ProviderRequest(model="", messages=[Message.user("x")]))
    assert response.stopReason == "refusal" and response.refusal == "I can't help with that."
    filtered = Fake(model="m", usage=None, choices=[Fake(finish_reason="content_filter", message=Fake(content="", tool_calls=None, refusal=None))])
    client, _ = openAiClient(filtered)
    assert OpenAiProvider({"model": "m"}, client=client).send(ProviderRequest(model="", messages=[Message.user("x")])).stopReason == "refusal"


def test_openai_streaming_puts_tool_calls_back_together():
    def chunk(content=None, toolCalls=None, finish=None, usage=None, choices=True):
        delta = Fake(content=content, tool_calls=toolCalls, refusal=None)
        return Fake(model="m", usage=usage, choices=[Fake(delta=delta, finish_reason=finish)] if choices else [])

    chunks = [
        chunk(content="Let me "), chunk(content="check."),
        chunk(toolCalls=[Fake(index=0, id="c1", function=Fake(name="orderStatus", arguments=""))]),
        chunk(toolCalls=[Fake(index=0, id=None, function=Fake(name=None, arguments='{"orderNumber":'))]),
        chunk(toolCalls=[Fake(index=1, id="c2", function=Fake(name="orderStatus", arguments='{"orderNumber": "7"}'))]),
        chunk(toolCalls=[Fake(index=0, id=None, function=Fake(name=None, arguments=' "1042"}'))]),
        chunk(finish="tool_calls"),
        chunk(usage=Fake(prompt_tokens=10, completion_tokens=4, prompt_tokens_details=None), choices=False),
    ]
    client, completions = openAiClient(iter(chunks))
    pieces = list(OpenAiProvider({"model": "m"}, client=client).stream(ProviderRequest(model="", messages=[Message.user("x")])))
    assert pieces[:2] == ["Let me ", "check."]
    final = pieces[2]
    assert final.text == "Let me check." and final.stopReason == "tools"
    assert final.toolCalls == [ToolCall("c1", "orderStatus", {"orderNumber": "1042"}), ToolCall("c2", "orderStatus", {"orderNumber": "7"})]
    assert final.usage.inputTokens == 10 and final.usage.outputTokens == 4
    assert completions.calls[0]["stream"] is True and completions.calls[0]["stream_options"] == {"include_usage": True}


def test_openai_needs_a_model_and_its_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)   # as if the package were not installed
    with pytest.raises(ConfigurationError, match="OPENAI_MODEL"):
        OpenAiProvider({}).defaultModel()
    with pytest.raises(ConfigurationError, match=r"pip install venom-ai\[openai\]"):
        OpenAiProvider({"model": "m"}).client()


@pytest.mark.parametrize("body, retryable", [
    ({"message": "You exceeded your current quota.", "code": "insufficient_quota"}, False),
    ({"message": "You have no credits remaining.", "code": None}, False),
    ({"message": "Rate limit reached for requests.", "code": "rate_limit_exceeded"}, True)])
def test_openai_without_credits_is_not_a_rate_limit(monkeypatch, body, retryable):
    class RateLimitError(Exception):
        code = body["code"]

    monkeypatch.setitem(sys.modules, "openai", Fake(RateLimitError=RateLimitError))
    error = OpenAiProvider({"model": "m"}).translate(RateLimitError(body["message"]))
    assert error.retryable is retryable and error.status == 429 and isinstance(error, RateLimited) is retryable
    assert ("no credits left" in str(error)) is not retryable
