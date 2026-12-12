"""The drivers against the real SDKs. Nothing leaves the machine: the SDK's HTTP client is
given a transport that answers from here, in the exact shape each provider sends on the wire."""

import json

import pytest

httpx = pytest.importorskip("httpx")

from venom_ai import Agent, Ai, tool  # noqa: E402
from venom_ai.providers.anthropic import AnthropicProvider  # noqa: E402
from venom_ai.providers.openai import OpenAiProvider  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8


@tool
def lookUpOrder(orderNumber):
    """Look up an order.

    orderNumber (text): The order number.
    """
    return {"number": orderNumber, "status": "shipped"}


class OrdersAgent(Agent):
    instructions = "You help with orders."
    tools = [lookUpOrder]


def sse(events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def answering(responses, seen, http=httpx):
    """An HTTP client that records each request and answers with the next prepared response.
    `http` is the HTTP package the SDK was built on."""
    waiting = list(responses)

    def handle(request):
        seen.append(json.loads(request.content))
        body, contentType = waiting.pop(0)
        return http.Response(200, content=body, headers={"content-type": contentType})

    return http.Client(transport=http.MockTransport(handle))


# Claude -------------------------------------------------------------------------------------------

def claudeMessage(content, stopReason):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": stopReason, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 7}}


def claudeStream(blocks, stopReason):
    events = [("message_start", {"type": "message_start", "message": claudeMessage([], None)})]
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}))
            for piece in block["pieces"]:
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": piece}}))
        else:
            events.append(("content_block_start", {"type": "content_block_start", "index": index,
                                                   "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}}))
            for piece in block["pieces"]:
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index,
                                                       "delta": {"type": "input_json_delta", "partial_json": piece}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stopReason, "stop_sequence": None},
                                     "usage": {"output_tokens": 7}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return sse(events), "text/event-stream"


def useClaude(responses):
    anthropic = pytest.importorskip("anthropic")
    seen = []
    try:
        import httpx2 as http  # what newer versions of the SDK are built on
    except ImportError:
        http = httpx
    client = anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=answering(responses, seen, http))
    Ai._providers["anthropic"] = AnthropicProvider({"key": "test-key"}, client=client)
    return seen


def test_claude_streams_text_runs_a_streamed_tool_call_and_streams_the_answer():
    seen = useClaude([
        claudeStream([{"type": "text", "pieces": ["Let me ", "check."]},
                      {"type": "tool_use", "id": "toolu_1", "name": "lookUpOrder", "pieces": ['{"orderNum', 'ber": "1042"}']}], "tool_use"),
        claudeStream([{"type": "text", "pieces": ["Order 1042 ", "has shipped."]}], "end_turn"),
    ])
    events = list(OrdersAgent().stream("Where is order 1042?", images=[PNG]))

    assert [event.text for event in events if event.type == "text"] == ["Let me ", "check.", "Order 1042 ", "has shipped."]
    assert [event.type for event in events if event.type != "text"] == ["tool_call", "tool_result", "done"]
    response = events[-1].response
    assert response.text == "Order 1042 has shipped." and response.steps == 2 and response.usage.inputTokens == 24
    assert response.toolCalls[0].arguments == {"orderNumber": "1042"} and "shipped" in response.toolResults[0].content

    first, second = seen
    assert first["stream"] is True and first["system"].endswith("You help with orders.")
    assert first["tools"][0]["name"] == "lookUpOrder" and first["tools"][0]["input_schema"]["required"] == ["orderNumber"]
    assert first["messages"][0]["content"][0]["type"] == "image" and first["messages"][0]["content"][0]["source"]["media_type"] == "image/png"
    # The second call carries Claude's own blocks back, then the tool's result
    assert second["messages"][1]["content"][1]["type"] == "tool_use" and second["messages"][1]["content"][1]["input"] == {"orderNumber": "1042"}
    assert second["messages"][2]["content"][0]["type"] == "tool_result" and second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"


def test_claude_answers_without_streaming_too():
    seen = useClaude([(json.dumps(claudeMessage([{"type": "text", "text": "Hello."}], "end_turn")).encode(), "application/json")])
    response = Agent().prompt("Hi")
    assert response.text == "Hello." and response.model == "claude-opus-5-5" and response.usage.outputTokens == 7
    assert "stream" not in seen[0] or seen[0]["stream"] is False


# OpenAI -------------------------------------------------------------------------------------------

def openAiStream(deltas, finishReason):
    chunks = [{"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
               "choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
    chunks.append({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finishReason}]})
    chunks.append({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [],
                   "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}})
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return body.encode(), "text/event-stream"


def test_openai_streams_text_runs_a_streamed_tool_call_and_streams_the_answer():
    openai = pytest.importorskip("openai")
    seen = []
    responses = [
        openAiStream([{"role": "assistant", "content": ""},
                      {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookUpOrder", "arguments": ""}}]},
                      {"tool_calls": [{"index": 0, "function": {"arguments": '{"orderNum'}}]},
                      {"tool_calls": [{"index": 0, "function": {"arguments": 'ber": "1042"}'}}]}], "tool_calls"),
        openAiStream([{"role": "assistant", "content": "Order 1042 "}, {"content": "has shipped."}], "stop"),
    ]
    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=answering(responses, seen))
    Ai._providers["openai"] = OpenAiProvider({"key": "test-key", "model": "test-model"}, client=client)

    class OnOpenAi(OrdersAgent):
        provider = "openai"

    events = list(OnOpenAi().stream("Where is order 1042?", images=[PNG]))

    assert [event.text for event in events if event.type == "text"] == ["Order 1042 ", "has shipped."]
    assert [event.type for event in events if event.type != "text"] == ["tool_call", "tool_result", "done"]
    response = events[-1].response
    assert response.text == "Order 1042 has shipped." and response.toolCalls[0].arguments == {"orderNumber": "1042"}
    assert response.usage.inputTokens == 24 and response.usage.outputTokens == 14

    first, second = seen
    assert first["stream"] is True and first["messages"][0] == {"role": "system", "content": "You help with orders."}
    assert first["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert second["messages"][2]["tool_calls"][0]["function"]["name"] == "lookUpOrder"
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"number": "1042", "status": "shipped"}'}
