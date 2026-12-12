"""The OpenAI-compatible driver (Groq, Mistral, OpenRouter, Ollama...), the Gemini driver, and
'provider/model' names. Nothing leaves the machine: the OpenAI SDK is given an HTTP client that
answers from here, and Gemini's client is a stand-in with the SDK's shape."""

import json
from types import SimpleNamespace

import pytest

from venom_ai import Agent, Ai, tool
from venom_ai.exceptions import ConfigurationError, ProviderError
from venom_ai.messages import STOP_REFUSAL, STOP_TOOLS
from venom_ai.providers.compatible import OpenAiCompatibleProvider
from venom_ai.providers.gemini import GeminiProvider


@tool
def lookUpOrder(orderNumber: str) -> dict:
    """Look up an order."""
    return {"number": orderNumber, "status": "shipped"}


class OrdersAgent(Agent):
    instructions = "You help with orders."
    tools = [lookUpOrder]


# OpenAI-compatible servers --------------------------------------------------------------------

def completion(content="", toolCalls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if toolCalls:
        message["tool_calls"] = toolCalls
    return {"id": "c1", "object": "chat.completion", "created": 1, "model": "llama-3.3-70b",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}


def serverAnswering(answers, seen, status=200):
    httpx = pytest.importorskip("httpx")
    waiting = list(answers)

    def handle(request):
        seen.append({"url": str(request.url), "body": json.loads(request.content), "auth": request.headers.get("authorization")})
        body, contentType = waiting.pop(0)
        return httpx.Response(status, content=body, headers={"content-type": contentType})

    return httpx.Client(transport=httpx.MockTransport(handle))


def asJson(data):
    return json.dumps(data).encode(), "application/json"


def compatible(config, answers, seen, status=200):
    openai = pytest.importorskip("openai")
    provider = OpenAiCompatibleProvider(config)
    # The client the driver would make, with the HTTP client swapped for one that answers from here
    provider._client = openai.OpenAI(api_key=provider.config["key"], base_url=provider.config["base_url"], max_retries=0,
                                     http_client=serverAnswering(answers, seen, status))
    return provider


def test_a_preset_server_is_reached_at_its_address_with_its_key_and_runs_tools(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    seen = []
    toolCall = [{"id": "call_1", "type": "function", "function": {"name": "lookUpOrder", "arguments": '{"orderNumber": "7"}'}}]
    provider = compatible({"driver": "groq", "model": "llama-3.3-70b"},
                          [asJson(completion(toolCalls=toolCall, finish="tool_calls")), asJson(completion("Order 7 has shipped."))], seen)
    Ai._providers["groq"] = provider

    class OnGroq(OrdersAgent):
        provider = "groq"
        maxTokens = 300

    response = OnGroq().prompt("Where is order 7?")
    assert response.text == "Order 7 has shipped." and response.provider == "groq" and response.steps == 2
    assert seen[0]["url"] == "https://api.groq.com/openai/v1/chat/completions" and seen[0]["auth"] == "Bearer groq-key"
    # These servers know max_tokens, not OpenAI's newer name for it
    assert seen[0]["body"]["max_tokens"] == 300 and "max_completion_tokens" not in seen[0]["body"]
    assert seen[1]["body"]["messages"][-1]["role"] == "tool"


def test_a_local_server_needs_only_an_address_and_a_server_that_only_knows_json_mode():
    seen = []
    provider = compatible({"driver": "openai-compatible", "name": "local", "base_url": "http://localhost:8080/v1",
                           "model": "my-model", "structured": "json_object"}, [asJson(completion('{"status": "ok"}'))], seen)
    Ai._providers["local"] = provider

    class Structured(Agent):
        provider = "local"
        schema = {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}

    response = Structured().prompt("Status?")
    assert response.data == {"status": "ok"} and response.provider == "local"
    assert seen[0]["url"].startswith("http://localhost:8080/v1/") and seen[0]["auth"] == "Bearer not-needed"
    assert seen[0]["body"]["response_format"] == {"type": "json_object"}


def test_mistral_streams_without_asking_for_token_counts(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "m-key")
    chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "mistral-large",
               "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]} for piece in ("Hel", "lo")]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    seen = []
    provider = compatible({"driver": "mistral", "model": "mistral-large"}, [(body.encode(), "text/event-stream")], seen)
    pieces = list(provider.stream(_request()))
    assert pieces[:2] == ["Hel", "lo"] and pieces[-1].text == "Hello"
    assert seen[0]["url"].startswith("https://api.mistral.ai/v1/") and "stream_options" not in seen[0]["body"]


def _request():
    from venom_ai.messages import Message, ProviderRequest

    return ProviderRequest(model="", messages=[Message.user("Hi")])


def test_a_rejected_key_names_the_server_not_openai():
    seen = []
    provider = compatible({"driver": "openrouter", "key": "bad", "model": "x/y"},
                          [asJson({"error": {"message": "invalid key"}})], seen, status=401)
    with pytest.raises(ConfigurationError) as raised:
        provider.send(_request())
    assert "openrouter" in str(raised.value) and "OPENAI_API_KEY" not in str(raised.value)


def test_a_server_with_no_address_or_no_model_is_a_clear_error():
    with pytest.raises(ConfigurationError, match="needs a base_url"):
        OpenAiCompatibleProvider({"driver": "openai-compatible", "model": "m"})
    with pytest.raises(ConfigurationError, match="groq/the-model-name"):
        OpenAiCompatibleProvider({"driver": "groq", "key": "k"}).defaultModel()


# Provider and model in one name ---------------------------------------------------------------

def test_a_model_name_can_say_which_provider_to_use(monkeypatch):
    fake = SimpleNamespace(requests=[])

    class Recording(OpenAiCompatibleProvider):
        def send(this, request):
            fake.requests.append(request)
            from venom_ai.messages import ProviderResponse

            return ProviderResponse(text="From Groq.", provider="groq")

    Ai._providers["groq"] = Recording({"driver": "groq", "key": "k", "model": "default-model"})

    class Named(Agent):
        model = "groq/llama-3.3-70b-versatile"

    assert Named().prompt("Hi").text == "From Groq."
    assert fake.requests[0].model == "llama-3.3-70b-versatile"


def test_only_a_known_provider_is_split_off_a_model_name():
    assert Ai.splitModel("groq/llama-3.3") == ("groq", "llama-3.3")
    assert Ai.splitModel("openai/gpt-5") == ("openai", "gpt-5")
    assert Ai.splitModel("gemini/gemini-3-pro") == ("gemini", "gemini-3-pro")
    assert Ai.splitModel("meta-llama/Llama-3") == (None, "meta-llama/Llama-3")
    assert Ai.splitModel("plain-model") == (None, "plain-model")
    # With a router as the default provider, 'maker/model' is that router's own model name
    Ai.configure({"default": "openrouter", "providers": {"openrouter": {"driver": "openrouter"}}})
    assert Ai.splitModel("anthropic/claude-x") == (None, "anthropic/claude-x")
    assert Ai.splitModel("openrouter/anthropic/claude-x") == ("openrouter", "anthropic/claude-x")


def test_well_known_providers_need_no_config_entry(monkeypatch):
    Ai.configure({"default": "anthropic", "providers": {}})
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert isinstance(Ai.makeProvider("groq"), OpenAiCompatibleProvider) and Ai.makeProvider("groq").name == "groq"
    gemini = Ai.makeProvider("gemini")
    assert isinstance(gemini, GeminiProvider) and gemini.config["key"] == "k"
    with pytest.raises(ConfigurationError, match="No AI provider named 'nope'"):
        Ai.makeProvider("nope")


# Gemini ---------------------------------------------------------------------------------------

def part(**fields):
    values = {"text": None, "thought": None, "function_call": None}
    values.update(fields)
    return SimpleNamespace(**values)


def answer(parts, finish="STOP", usage=(11, 6), blocked=None):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason=finish)],
        usage_metadata=SimpleNamespace(prompt_token_count=usage[0], candidates_token_count=usage[1],
                                       thoughts_token_count=2, cached_content_token_count=1),
        model_version="gemini-3-pro", prompt_feedback=SimpleNamespace(block_reason=blocked) if blocked else None)


class FakeModels:
    def __init__(this, answers):
        this.answers = list(answers)
        this.calls = []

    def generate_content(this, **arguments):
        this.calls.append(arguments)
        return this.answers.pop(0)

    def generate_content_stream(this, **arguments):
        this.calls.append(arguments)
        return iter(this.answers.pop(0))


def gemini(answers):
    models = FakeModels(answers)
    return GeminiProvider({"key": "k", "model": "gemini-3-pro"}, client=SimpleNamespace(models=models)), models


def test_gemini_runs_a_tool_and_sends_the_call_back_as_it_came():
    call = SimpleNamespace(id="fc_1", name="lookUpOrder", args={"orderNumber": "9"})
    provider, models = gemini([answer([part(function_call=call)]), answer([part(text="Order 9 "), part(text="shipped.")])])
    Ai._providers["gemini"] = provider

    class OnGemini(OrdersAgent):
        provider = "gemini"
        effort = "low"
        maxTokens = 200

    response = OnGemini().prompt("Where is order 9?", images=[b"\x89PNG\r\n\x1a\n" + b"0" * 8])
    assert response.text == "Order 9 shipped." and response.provider == "gemini" and response.model == "gemini-3-pro"
    assert response.usage.inputTokens == 20 and response.usage.outputTokens == 16
    first, second = models.calls
    assert first["model"] == "gemini-3-pro"
    config = first["config"]
    assert config["system_instruction"] == "You help with orders." and config["max_output_tokens"] == 200
    assert config["thinking_config"] == {"thinking_level": "LOW"}
    declaration = config["tools"][0]["function_declarations"][0]
    assert declaration["name"] == "lookUpOrder" and declaration["parameters_json_schema"]["required"] == ["orderNumber"]
    assert first["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"
    # The model's own turn goes back as it came; the result carries the call's id
    assert second["contents"][1] == {"role": "model", "parts": [part(function_call=call)]}
    assert second["contents"][2]["parts"][0]["function_response"]["id"] == "fc_1"
    assert json.loads(second["contents"][2]["parts"][0]["function_response"]["response"]["output"])["status"] == "shipped"


def test_gemini_streams_and_leaves_thoughts_out_and_numbers_unnumbered_calls():
    call = SimpleNamespace(id=None, name="lookUpOrder", args={"orderNumber": "1"})
    provider, _models = gemini([[answer([part(text="thinking...", thought=True)]), answer([part(text="Hel")]),
                                 answer([part(text="lo"), part(function_call=call)])]])
    pieces = list(provider.stream(_request()))
    assert pieces[:2] == ["Hel", "lo"]
    final = pieces[-1]
    assert final.text == "Hello" and final.stopReason == STOP_TOOLS and final.toolCalls[0].id.startswith("venom_")
    # An id Gemini did not give is never sent back to it
    from venom_ai.messages import Message

    sent = provider.messages([Message.assistant("", final.toolCalls)])
    assert sent[0]["parts"][0]["function_call"] == {"name": "lookUpOrder", "args": {"orderNumber": "1"}}


def test_gemini_structured_answers_and_refusals():
    provider, models = gemini([answer([part(text='{"ok": true}')]), answer([], finish="SAFETY"), answer([], blocked="PROHIBITED_CONTENT")])
    from venom_ai.messages import Message, ProviderRequest

    provider.send(ProviderRequest(model="", messages=[Message.user("Hi")], schema={"type": "object"}))
    assert models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert models.calls[0]["config"]["response_json_schema"] == {"type": "object"}
    stopped = provider.send(_request())
    assert stopped.stopReason == STOP_REFUSAL and "SAFETY" in stopped.refusal
    blocked = provider.send(_request())
    assert blocked.stopReason == STOP_REFUSAL and "PROHIBITED_CONTENT" in blocked.refusal


def test_gemini_signatures_kept_as_json_go_back_as_bytes():
    from venom_ai.messages import Message

    provider, _models = gemini([])
    kept = Message("assistant", "", provider="gemini", raw=[{"text": "Hi", "thought_signature": "c2lnbmF0dXJl"}])
    assert provider.messages([kept])[0]["parts"][0]["thought_signature"] == b"signature"


def test_gemini_failures_become_provider_errors():
    class Failing(FakeModels):
        def generate_content(this, **arguments):
            raise RuntimeError("socket closed")

    provider = GeminiProvider({"model": "m"}, client=SimpleNamespace(models=Failing([])))
    with pytest.raises((ProviderError, RuntimeError)):
        provider.send(_request())
    with pytest.raises(ConfigurationError, match="GEMINI_MODEL"):
        GeminiProvider({}).defaultModel()


def test_ai_fake_still_wins_over_a_provider_named_in_the_model():
    fake = Ai.fake(["Faked."])

    class Named(Agent):
        model = "groq/llama"

    assert Named().prompt("Hi").text == "Faked."
    assert fake.requests[0].model == "llama"
