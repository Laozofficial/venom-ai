"""The agent loop, against a scripted model."""
import threading
from dataclasses import dataclass
from typing import Literal

import pytest

from venom_ai import (
    Agent,
    Ai,
    MaxStepsExceeded,
    MemoryStore,
    Message,
    ModelRefused,
    ProviderError,
    ProviderResponse,
    RateLimited,
    StrayRequest,
    StructuredOutputError,
    Tool,
    ToolCall,
    ToolError,
    tool,
)


@tool
def orderStatus(orderNumber: str) -> dict:
    """Look up where an order is.

    orderNumber: The number printed on the receipt.
    """
    return {"order": orderNumber, "status": "shipped"}


class SupportAgent(Agent):
    instructions = "You help customers with their orders."
    tools = [orderStatus]


def test_a_plain_question_gets_a_plain_answer():
    fake = Ai.fake(["Hello there."])
    response = SupportAgent().prompt("Hi")
    assert response.text == "Hello there." and str(response) == "Hello there."
    assert response.steps == 1 and response.usage.totalTokens == 15
    fake.assertPrompted("Hi")
    assert fake.requests[0].instructions == "You help customers with their orders."
    assert [tool.toolName() for tool in fake.requests[0].tools] == ["orderStatus"]


def test_the_model_calls_a_tool_and_reads_its_result():
    fake = Ai.fake([ToolCall("call_1", "orderStatus", {"orderNumber": "1042"}), "Order 1042 has shipped."])
    response = SupportAgent().prompt("Where is order 1042?")
    assert response.text == "Order 1042 has shipped."
    assert response.steps == 2 and response.usage.inputTokens == 20
    assert response.toolCalls[0].name == "orderStatus"
    assert '"status": "shipped"' in response.toolResults[0].content
    fake.assertToolResult("orderStatus", containing="shipped")
    assert [message.role for message in response.messages] == ["user", "assistant", "tool", "assistant"]


def test_wrong_arguments_are_reported_to_the_model_not_raised():
    Ai.fake([ToolCall("call_1", "orderStatus", {"orderNumber": 1042}), "Sorry, try again."])
    response = SupportAgent().prompt("Where is it?")
    assert response.toolResults[0].isError
    assert "orderNumber must be a string" in response.toolResults[0].content


def test_an_unknown_tool_is_reported_to_the_model():
    Ai.fake([ToolCall("call_1", "deleteEverything", {}), "I cannot do that."])
    response = SupportAgent().prompt("Delete everything")
    assert response.toolResults[0].isError and "no tool named 'deleteEverything'" in response.toolResults[0].content


def test_a_failing_tool_is_reported_to_the_model():
    @tool
    def explode() -> str:
        """Always fails."""
        raise RuntimeError("the database is down")

    @tool
    def polite() -> str:
        """Fails with a message meant for the model."""
        raise ToolError("That order was already refunded.")

    Ai.fake([[ToolCall("1", "explode", {}), ToolCall("2", "polite", {})], "Something went wrong."])
    response = Ai.agent(tools=[explode, polite]).prompt("Go")
    assert response.toolResults[0].isError and "RuntimeError: the database is down" in response.toolResults[0].content
    assert response.toolResults[1].content == "That order was already refunded."


def test_several_tool_calls_in_one_turn_run_side_by_side_and_keep_their_order():
    bothRunning = threading.Barrier(2, timeout=5)

    @tool
    def slow(label: str) -> str:
        """Waits until the other call is running too."""
        bothRunning.wait()
        return label

    Ai.fake([[ToolCall("1", "slow", {"label": "first"}), ToolCall("2", "slow", {"label": "second"})], "Done."])
    response = Ai.agent(tools=[slow]).prompt("Go")
    assert [result.content for result in response.toolResults] == ["first", "second"]
    assert [result.callId for result in response.toolResults] == ["1", "2"]


def test_a_tool_that_needs_approval_is_refused_unless_the_agent_says_yes():
    ran = []

    class RefundOrder(Tool):
        description = "Refund an order."
        needsApproval = True

        def handle(this, orderNumber: str) -> str:
            ran.append(orderNumber)
            return "Refunded."

    class Careful(Agent):
        tools = [RefundOrder]

    class Trusting(Careful):
        def approve(this, call):
            return call.arguments["orderNumber"] == "1042" or "Only order 1042 may be refunded."

    Ai.fake([ToolCall("1", "refund_order", {"orderNumber": "1042"}), "No."])
    refused = Careful().prompt("Refund 1042")
    assert refused.toolResults[0].isError and refused.toolResults[0].content == "This action was not approved." and ran == []

    Ai.fake([ToolCall("1", "refund_order", {"orderNumber": "1042"}), "Refunded."])
    assert Trusting().prompt("Refund 1042").toolResults[0].content == "Refunded." and ran == ["1042"]

    Ai.fake([ToolCall("1", "refund_order", {"orderNumber": "7"}), "No."])
    assert Trusting().prompt("Refund 7").toolResults[0].content == "Only order 1042 may be refunded."


def test_the_step_limit_stops_a_model_that_never_stops_calling_tools():
    Ai.fake(lambda request: ToolCall("x", "orderStatus", {"orderNumber": "1"}))
    agent = SupportAgent()
    agent.maxSteps = 3
    with pytest.raises(MaxStepsExceeded) as caught:
        agent.prompt("Loop")
    assert caught.value.response.steps == 3 and len(caught.value.response.toolResults) == 3


def test_a_refusal_is_raised_with_what_the_model_returned():
    Ai.fake([ProviderResponse(stopReason="refusal", refusal="Not something I can help with.")])
    with pytest.raises(ModelRefused, match="Not something I can help with"):
        SupportAgent().prompt("Something bad")


def test_a_paused_turn_is_sent_again():
    fake = Ai.fake([ProviderResponse(text="Working", stopReason="pause"), "Finished."])
    assert SupportAgent().prompt("Long job").text == "Finished."
    fake.assertSentCount(2)


# Structured answers --------------------------------------------------------------------------------

@dataclass
class Review:
    sentiment: Literal["positive", "negative"]
    score: int
    topics: list[str]


def test_a_structured_answer_comes_back_as_the_dataclass():
    fake = Ai.fake([{"sentiment": "positive", "score": 9, "topics": ["delivery"]}])
    review = Ai.structured("Great delivery!", Review)
    assert review == Review("positive", 9, ["delivery"])
    schema = fake.requests[0].schema
    assert schema["required"] == ["sentiment", "score", "topics"] and schema["additionalProperties"] is False
    assert schema["properties"]["sentiment"] == {"enum": ["positive", "negative"]}


def test_a_structured_answer_that_does_not_fit_is_sent_back_once_for_correction():
    fake = Ai.fake(['```json\n{"sentiment": "mixed", "score": 9, "topics": []}\n```',
                    {"sentiment": "negative", "score": 2, "topics": []}])
    assert Ai.structured("Meh", Review).sentiment == "negative"
    assert "sentiment must be one of" in fake.requests[1].messages[-1].text


def test_a_structured_answer_that_never_fits_raises():
    Ai.fake(["not json", "still not json"])
    with pytest.raises(StructuredOutputError) as caught:
        Ai.structured("Meh", Review)
    assert caught.value.text == "still not json"


def test_a_structured_answer_accepts_a_plain_json_schema():
    Ai.fake([{"city": "Lagos"}])
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    assert Ai.structured("Where?", schema) == {"city": "Lagos"}


# Retries and failover ------------------------------------------------------------------------------

def test_a_passing_failure_is_retried_with_a_growing_wait():
    fake = Ai.fake([ProviderError("overloaded", retryable=True), RateLimited("slow down", retryAfter=3), "Got there."])
    assert SupportAgent().prompt("Hi").text == "Got there."
    fake.assertSentCount(3)
    assert Ai.waits == [0.5, 3]


def test_a_failure_that_will_not_pass_is_raised_at_once():
    fake = Ai.fake([ProviderError("bad request", status=400)])
    with pytest.raises(ProviderError, match="bad request"):
        SupportAgent().prompt("Hi")
    fake.assertSentCount(1)


def test_the_next_provider_is_used_when_the_first_keeps_failing():
    from venom_ai import FakeProvider

    broken = FakeProvider(lambda request: ProviderError("down", retryable=True))
    healthy = FakeProvider(["From the second provider."])
    Ai.restore()
    Ai.sleep = lambda seconds: None
    Ai.configure({"default": "first", "retries": 1,
                  "providers": {"first": {"driver": "broken"}, "second": {"driver": "healthy"}}})
    Ai.extend("broken", lambda config: broken).extend("healthy", lambda config: healthy)
    events = []
    Ai.listen(lambda name, details: events.append(name))

    class Resilient(Agent):
        model = "model-of-the-first-provider"
        fallback = ["second"]

    assert Resilient().prompt("Hi").text == "From the second provider."
    assert len(broken.requests) == 2 and healthy.requests[0].model == ""
    assert "failed_over" in events and "retrying" in events


def test_a_real_provider_is_never_reached_by_accident():
    with pytest.raises(StrayRequest):
        SupportAgent().prompt("Hi")


# Streaming -----------------------------------------------------------------------------------------

def test_streaming_yields_text_tools_and_the_final_answer():
    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1042"}), "It has shipped."])
    events = list(SupportAgent().stream("Where is order 1042?"))
    assert [event.type for event in events] == ["tool_call", "tool_result", "text", "text", "text", "done"]
    assert "".join(event.text for event in events if event.type == "text") == "It has shipped."
    assert events[-1].response.text == "It has shipped."
    assert events[0].toDict() == {"type": "tool_call", "tool": "orderStatus", "arguments": {"orderNumber": "1042"}}
    assert events[-1].toDict()["type"] == "done"


# Conversations -------------------------------------------------------------------------------------

def test_a_conversation_is_remembered_between_runs():
    fake = Ai.fake(["Nice to meet you, Ada.", "Your name is Ada."])
    first = SupportAgent().conversation().prompt("My name is Ada.")
    second = SupportAgent().conversation(first.conversationId).prompt("What is my name?")
    assert second.text == "Your name is Ada."
    assert [message.text for message in fake.requests[1].messages] == ["My name is Ada.", "Nice to meet you, Ada.", "What is my name?"]
    SupportAgent().conversation(first.conversationId).forget()
    assert Ai.memory().load(first.conversationId) == []


def test_tool_calls_survive_being_stored():
    store = MemoryStore()
    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1042"}), "Shipped.", "Yes."])
    SupportAgent().conversation("abc", store).prompt("Where is order 1042?")
    loaded = store.load("abc")
    assert loaded[1].toolCalls[0].arguments == {"orderNumber": "1042"} and loaded[2].toolResults[0].name == "orderStatus"
    assert SupportAgent().conversation("abc", store).prompt("Sure?").text == "Yes."


def test_history_is_trimmed_at_a_user_message_never_between_a_call_and_its_result():
    fake = Ai.fake(["ok"])
    history = [Message.user("one"), Message.assistant("two"), Message.user("three"),
               Message.assistant(toolCalls=[ToolCall("1", "orderStatus", {"orderNumber": "1"})]),
               Message.tool([]), Message.assistant("six")]
    agent = SupportAgent()
    agent.maxHistory = 4
    agent.prompt("seven", history)
    assert [message.text for message in fake.requests[0].messages] == ["seven"]
    agent.maxHistory = 5
    agent.prompt("seven", history)
    assert [message.role for message in fake.requests[1].messages] == ["user", "assistant", "tool", "assistant", "user"]


def test_events_are_emitted_for_logs_and_cost_tracking():
    seen = []
    Ai.listen(lambda name, details: seen.append(name))
    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1"}), "Done."])
    SupportAgent().prompt("Go")
    assert seen == ["prompting", "responded", "tool_calling", "tool_called", "prompting", "responded"]


def test_ai_text_is_the_one_line_form():
    fake = Ai.fake(["A haiku."])
    assert Ai.text("Write a haiku", instructions="Be brief.", model="some-model") == "A haiku."
    assert fake.requests[0].model == "some-model" and fake.requests[0].instructions == "Be brief."
