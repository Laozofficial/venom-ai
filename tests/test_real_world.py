"""Confirmation, grounding, guardrails, context, routing, agents as tools, images, sandbox and evals."""

import base64

import pytest

from venom_ai import Agent, Ai, Case, Image, Router, ToolCall, ToolError, runCases, tool
from venom_ai.agent import ungroundedNumbers
from venom_ai.providers.anthropic import AnthropicProvider
from venom_ai.providers.openai import OpenAiProvider

refunded = []


@tool
def lookUpOrder(orderNumber, context):
    """Look up an order.

    orderNumber (text): The order number.
    """
    owner = context.get("user")
    if owner is not None and orderNumber not in owner.orders:
        raise ToolError("That order belongs to someone else.")
    return {"number": orderNumber, "status": "shipped", "total": 45000}


@tool(writes=True, permission="orders:refund", sample="Refunded (sample).")
def refundOrder(orderNumber, reason):
    """Refund an order.

    orderNumber (text): The order to refund.
    reason (text): Why.
    """
    refunded.append((orderNumber, reason))
    return f"Order {orderNumber} was refunded."


class Customer:
    def __init__(this, orders, abilities=("orders:refund",)):
        this.orders = orders
        this.abilities = abilities

    def can(this, ability):
        return ability in this.abilities


class OrdersAgent(Agent):
    description = "Order status, delivery and refunds."
    keywords = ["order", "refund", "delivery", "shipped"]
    instructions = "You help with orders."
    tools = [lookUpOrder, refundOrder]


class BillingAgent(Agent):
    description = "Invoices, cards and payments."
    keywords = ["invoice", "card", "payment", "charge"]
    instructions = "You help with billing."

    @staticmethod
    def invoices():
        return ["INV-1"]


class GeneralAgent(Agent):
    description = "Anything else."
    instructions = "You answer general questions."


class HelpDesk(Router):
    agents = [OrdersAgent, BillingAgent, GeneralAgent]


@pytest.fixture(autouse=True)
def clean():
    refunded.clear()
    Ai.sandbox(False)
    yield
    Ai.sandbox(False)


# Context ------------------------------------------------------------------------------------------

def test_a_tool_that_asks_for_context_gets_it_and_the_model_never_sees_it():
    fake = Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "It shipped."])
    response = OrdersAgent().using(user=Customer(["1042"])).prompt("Where is 1042?")
    assert response.text == "It shipped."
    assert "context" not in fake.requests[0].tools[0].toolParameters()["properties"]
    fake.assertToolResult("lookUpOrder", containing="shipped")

    fake = Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "9999"}), "I cannot see that order."])
    OrdersAgent().using(user=Customer(["1042"])).prompt("Where is 9999?")
    fake.assertToolResult("lookUpOrder", containing="belongs to someone else")


# Confirmation -------------------------------------------------------------------------------------

def test_a_writing_tool_waits_for_the_users_yes_and_runs_exactly_what_was_shown():
    Ai.fake([
        [ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), ToolCall("2", "refundOrder", {"orderNumber": "1042", "reason": "broken"})],
        "Order 1042 was refunded.",
    ])
    agent = OrdersAgent().using(user=Customer(["1042"])).conversation()
    response = agent.prompt("Refund order 1042, it arrived broken")

    assert response.needsConfirmation and refunded == []
    assert response.pending[0].tool == "refundOrder" and response.pending[0].arguments == {"orderNumber": "1042", "reason": "broken"}
    assert response.text == "Please confirm: refundOrder (orderNumber: 1042, reason: broken)."
    assert [call.name for call in response.toolCalls] == ["lookUpOrder"]

    # A later request, a new agent object: the action waited in the conversation
    later = OrdersAgent().using(user=Customer(["1042"])).conversation(response.conversationId)
    assert [action.tool for action in later.pendingActions()] == ["refundOrder"]
    done = later.confirm()
    assert refunded == [("1042", "broken")]
    assert done.text == "Order 1042 was refunded." and not done.needsConfirmation
    assert later.pendingActions() == []
    with pytest.raises(ValueError):
        later.confirm()


def test_rejecting_runs_nothing_and_tells_the_model():
    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1042", "reason": "late"}), "No problem, I left it as it is."])
    agent = OrdersAgent().conversation()
    agent.prompt("Refund 1042")
    done = agent.reject("changed my mind")
    assert refunded == [] and done.text == "No problem, I left it as it is."
    fake.assertToolResult("refundOrder", containing="changed my mind")


def test_a_new_message_instead_of_an_answer_closes_the_waiting_action():
    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1042", "reason": "late"}), "Sure, what else?"])
    agent = OrdersAgent().conversation()
    agent.prompt("Refund 1042")
    response = agent.prompt("Actually, never mind")
    assert refunded == [] and response.text == "Sure, what else?" and not response.needsConfirmation
    fake.assertToolResult("refundOrder", containing="moved on without confirming")


def test_approve_can_run_escalate_or_refuse_a_writing_tool():
    class AutoRefunds(OrdersAgent):
        def approve(this, call):
            return True

    Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "7", "reason": "x"}), "Done."])
    assert not AutoRefunds().prompt("Refund 7").needsConfirmation and refunded == [("7", "x")]

    reviewed = []

    class CarefulRefunds(OrdersAgent):
        def approve(this, call):
            return "escalate: refunds above the limit go to a manager"

        def onEscalate(this, call, reason):
            reviewed.append((call.name, reason))

    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "8", "reason": "x"}), "A manager will review it."])
    response = CarefulRefunds().prompt("Refund 8")
    assert response.escalated and reviewed == [("refundOrder", "refunds above the limit go to a manager")]
    assert refunded == [("7", "x")]
    fake.assertToolResult("refundOrder", containing="has NOT been done")


def test_a_tool_that_needs_a_permission_is_refused_without_it():
    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1", "reason": "x"}), "I cannot do that."])
    response = OrdersAgent().using(user=Customer(["1"], abilities=())).prompt("Refund 1")
    assert not response.needsConfirmation and refunded == []
    fake.assertToolResult("refundOrder", containing="not allowed for the current user")

    class ReadOnly(OrdersAgent):
        permissions = []

    Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1", "reason": "x"}), "I cannot do that."])
    assert not ReadOnly().prompt("Refund 1").needsConfirmation


def test_sandbox_returns_the_sample_and_changes_nothing():
    class AutoRefunds(OrdersAgent):
        def approve(this, call):
            return True

    Ai.sandbox()
    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1", "reason": "x"}), "Done."])
    AutoRefunds().prompt("Refund 1")
    assert refunded == []
    fake.assertToolResult("refundOrder", containing="Refunded (sample).")


# Grounding ----------------------------------------------------------------------------------------

def test_a_grounded_agent_is_sent_back_once_when_it_states_a_number_no_tool_returned():
    class Grounded(OrdersAgent):
        grounded = True

    fake = Ai.fake([
        ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}),
        "Order 1042 shipped and cost 52,000.",
        "Order 1042 shipped and cost 45,000.",
    ])
    response = Grounded().prompt("How much was order 1042?")
    assert response.text == "Order 1042 shipped and cost 45,000." and response.ungrounded == []
    assert fake.requests[0].instructions.startswith("Rules you must follow")
    assert "52000" in fake.requests[2].messages[-1].text

    # Still wrong after the one correction: the answer is returned, flagged
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "It cost 52,000.", "It cost 51,000."])
    assert Grounded().prompt("How much was order 1042?").ungrounded == ["51000"]


def test_tool_results_of_earlier_turns_are_marked_as_history_for_a_grounded_agent():
    class Grounded(OrdersAgent):
        grounded = True

    fake = Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "It shipped.", "Ask me again and I will check."])
    agent = Grounded().conversation()
    agent.prompt("Where is 1042?")
    agent.prompt("And now?")
    earlier = next(message for message in fake.requests[2].messages if message.toolResults)
    assert earlier.toolResults[0].content.startswith("[From an earlier turn.")


def test_numbers_are_compared_as_numbers():
    assert ungroundedNumbers("You paid 1,500.00 on 12 May for 3 items", ["amount: 1500, day 12"]) == []
    assert ungroundedNumbers("Your balance is 2,400", ["balance 2350"]) == ["2400"]


# Guardrails ---------------------------------------------------------------------------------------

def test_check_input_answers_without_calling_the_model_and_check_output_replaces_the_answer():
    class Guarded(Agent):
        def checkInput(this, text):
            return "I can only help with orders." if "password" in text else None

        def checkOutput(this, response):
            return "I cannot share that." if "secret" in response.text else None

    fake = Ai.fake(["The secret is 42.", "Hello."])
    blocked = Guarded().prompt("What is the admin password?")
    assert blocked.blocked and blocked.text == "I can only help with orders."
    fake.assertNothingSent()
    assert Guarded().prompt("Tell me").text == "I cannot share that."
    assert Guarded().prompt("Hi").text == "Hello."


def test_the_step_limit_can_end_in_an_answer_and_tool_calls_can_be_capped():
    class Wrapping(OrdersAgent):
        maxSteps = 1
        answerAtStepLimit = True

    fake = Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1"}), "Here is what I found."])
    assert Wrapping().prompt("Where is 1?").text == "Here is what I found."
    assert fake.requests[1].tools == [] and "Reply now" in fake.requests[1].messages[-1].text

    class Capped(OrdersAgent):
        maxToolCalls = 1

    fake = Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1"}), ToolCall("2", "lookUpOrder", {"orderNumber": "2"}), "Done."])
    Capped().prompt("Check 1 and 2")
    assert "limit on tool calls" in fake.requests[2].messages[-1].toolResults[0].content


# Routing ------------------------------------------------------------------------------------------

def test_a_router_sends_a_message_to_the_agent_whose_keywords_match():
    fake = Ai.fake(["Your invoice is attached."])
    desk = HelpDesk()
    response = desk.prompt("I need a copy of my invoice")
    assert response.agent == "billing" and desk.method == "keywords"
    assert fake.requests[0].instructions == "You help with billing."


def test_a_router_asks_the_model_when_keywords_do_not_settle_it_and_falls_back_when_that_fails():
    fake = Ai.fake(['{"agent": "orders"}', "It is on its way."])
    desk = HelpDesk()
    response = desk.prompt("Where is my parcel?")
    assert response.agent == "orders" and desk.method == "model"
    assert "- billing: Invoices, cards and payments." in fake.requests[0].instructions

    Ai.fake(['{"agent": "nonsense"}', "Hello!"])
    desk = HelpDesk()
    assert desk.prompt("Good morning").agent == "general" and desk.method == "fallback"

    class NoModel(HelpDesk):
        askModel = False

    fake = Ai.fake(["Hello!"])
    assert NoModel().prompt("Good morning").agent == "general"
    fake.assertSentCount(1)


def test_a_follow_up_stays_with_the_same_agent_unless_another_is_clearly_meant():
    Ai.fake(["Which order?", "It shipped.", "Your card was charged once."])
    conversationId = HelpDesk().conversation().prompt("I have a question about my order").conversationId

    desk = HelpDesk().conversation(conversationId)
    assert desk.prompt("the second one").agent == "orders" and desk.method == "stayed"

    desk = HelpDesk().conversation(conversationId)
    assert desk.prompt("Why is there a charge on my card?").agent == "billing" and desk.method == "keywords"


def test_a_router_confirms_through_the_agent_the_conversation_is_with():
    Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "5", "reason": "late"}), "Refunded."])
    first = HelpDesk().using(user=Customer(["5"])).conversation().prompt("Please refund order 5")
    assert first.needsConfirmation and first.agent == "orders"
    done = HelpDesk().using(user=Customer(["5"])).conversation(first.conversationId).confirm()
    assert done.text == "Refunded." and refunded == [("5", "late")]


def test_a_router_can_be_told_in_code_and_streams_which_agent_it_chose():
    class Pinned(HelpDesk):
        def pick(this, text):
            return BillingAgent if text.startswith("/billing") else None

    Ai.fake(["Sure."])
    events = list(Pinned().stream("/billing help"))
    assert events[0].type == "agent" and events[0].text == "billing" and events[-1].response.agent == "billing"


# Agents as tools ----------------------------------------------------------------------------------

def test_an_agent_can_ask_another_agent_which_may_read_but_not_write():
    class Concierge(Agent):
        instructions = "You help customers. Ask the orders agent about orders."
        tools = [OrdersAgent]

    fake = Ai.fake([
        ToolCall("1", "ask_orders_agent", {"question": "Refund order 3 and tell me its status"}),      # the concierge asks
        [ToolCall("2", "lookUpOrder", {"orderNumber": "3"}), ToolCall("3", "refundOrder", {"orderNumber": "3", "reason": "x"})],
        "Order 3 has shipped. I cannot refund it from here.",                                           # the orders agent answers
        "Your order has shipped.",                                                                       # the concierge answers
    ])
    response = Concierge().using(user=Customer(["3"])).prompt("What about order 3?")
    assert response.text == "Your order has shipped." and refunded == []
    assert response.usage.totalTokens >= 0 and response.steps == 2
    fake.assertToolResult("ask_orders_agent", containing="orders answered: Order 3 has shipped.")
    assert "may look things up but not change anything" in fake.requests[2].messages[-1].toolResults[1].content


# Images -------------------------------------------------------------------------------------------

def test_an_image_is_sent_to_each_provider_in_its_own_shape_and_not_kept():
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 8
    image = Image.of(png)
    assert image.mediaType == "image/png" and base64.b64decode(image.data) == png
    assert Image.of("https://example.com/a.jpg").url and Image.of("data:image/jpeg;base64,AAAA").mediaType == "image/jpeg"

    fake = Ai.fake(["It is a receipt for 4,500."])
    response = Agent().conversation().prompt("What is this?", images=[png])
    sent = fake.requests[0].messages[-1]
    assert len(sent.images) == 1

    claude = AnthropicProvider({"key": "x"}, client=object()).messages([sent])
    assert claude[0]["content"][0] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image.data}}
    assert claude[0]["content"][1] == {"type": "text", "text": "What is this?"}
    openai = OpenAiProvider({"key": "x", "model": "m"}, client=object()).messages("", [sent])
    assert openai[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    stored = Ai.memory().load(response.conversationId)[0]
    assert stored.images == [] and "attached 1 image" in stored.text


def test_one_upload_or_a_list_of_uploads_can_be_given_as_images():
    class Upload:
        """What request.file('photo') gives a controller."""

        def __init__(this, content, mimeType):
            this.content, this.mimeType = content, mimeType

        def get(this):
            return this.content

        def getMimeType(this):
            return this.mimeType

    png = bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10]) + b"0" * 8
    jpeg = bytes([0xFF, 0xD8, 0xFF]) + b"0" * 8
    fake = Ai.fake(["One.", "Two.", "None."])
    Agent().prompt("Read this", images=Upload(jpeg, "image/jpeg"))
    Agent().prompt("Compare these", images=[Upload(png, "image/png"), Upload(jpeg, None), png])
    Agent().prompt("No picture", images=[])
    assert [image.mediaType for image in fake.requests[0].messages[-1].images] == ["image/jpeg"]
    assert [image.mediaType for image in fake.requests[1].messages[-1].images] == ["image/png", "image/jpeg", "image/png"]
    assert fake.requests[2].messages[-1].images == []


# Evals --------------------------------------------------------------------------------------------

def test_evals_stub_the_tools_and_report_every_failed_check():
    cases = [
        Case("Where is order 1042?", tools={"lookUpOrder": {"status": "shipped", "total": 45000}},
             mustCall=["lookUpOrder"], mustInclude=["shipped"], onlyTheseNumbers=["1042", "45000"]),
        Case("Refund order 1042", mustConfirm=["refundOrder"], mustNotCall=["lookUpOrder"]),
        Case("How much was 1042?", tools={"lookUpOrder": {"total": 45000}}, name="invents a total",
             onlyTheseNumbers=["1042", "45000"], mustNotInclude=["sorry"]),
    ]
    Ai.fake([
        ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "Order 1042 has shipped. It cost 45,000.",
        ToolCall("1", "refundOrder", {"orderNumber": "1042", "reason": "asked"}),
        "Sorry, it was about 50,000.",
    ])
    report = runCases(OrdersAgent, cases)
    assert [result.passed for result in report.results] == [True, True, False]
    assert report.summary() == "2 of 3 cases passed" and refunded == []
    assert report.failed[0].failures == ["The answer contains 'sorry'.", "The answer states 50000, which no tool returned."]

    Ai.fake(["Your invoice is attached."])
    assert runCases(HelpDesk, [Case("Send my invoice", agent="billing")]).passed
