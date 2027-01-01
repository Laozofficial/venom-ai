"""Several messages, or several answers to one question, sent to a conversation at the same moment."""

import threading

import pytest
from tests.test_simultaneous_saves import DATABASES, database, openDatabase, together  # noqa: F401

from venom_ai import Agent, Ai, ConversationStore, DatabaseStore, FileStore, MemoryStore, Router, ToolCall, WorkingMemory, tool
from venom_ai.messages import ASSISTANT, TOOL, USER, Message

refunded = []
during = {}


@tool
def lookUpOrder(orderNumber):
    """Look up an order.

    orderNumber (text): The order number.
    """
    return f"Order {orderNumber} was shipped."


@tool(writes=True)
def refundOrder(orderNumber):
    """Refund an order.

    orderNumber (text): The order to refund.
    """
    during.pop("refund", lambda: None)()
    refunded.append(orderNumber)
    return f"Order {orderNumber} was refunded."


class Support(Agent):
    instructions = "You help with orders."
    tools = [lookUpOrder, refundOrder]


class OldStore:
    """A store written before update() existed, that does not extend ConversationStore either."""

    def __init__(this):
        this.inner = MemoryStore()

    def load(this, conversationId):
        return this.inner.load(conversationId)

    def save(this, conversationId, messages, agent=""):
        this.inner.save(conversationId, messages, agent)

    def forget(this, conversationId):
        this.inner.forget(conversationId)


@pytest.fixture(autouse=True)
def clean():
    refunded.clear()
    during.clear()
    yield
    Ai.restore()


@pytest.fixture(params=["memory", "file", *DATABASES], ids=lambda kind: kind if isinstance(kind, str) else kind["driver"])
def store(request, tmp_path):
    if request.param == "memory":
        yield MemoryStore()
    elif request.param == "file":
        yield FileStore(tmp_path / "ai")
    else:
        with openDatabase(request.param, tmp_path):
            yield DatabaseStore()


def support(store):
    return Support().conversation("chat", store)


def spoken(store, conversationId="chat"):
    return [(message.role, message.text) for message in store.load(conversationId) if message.role in (USER, ASSISTANT) and message.text]


def assertWhole(messages):
    """Every tool call is followed by its results, which is what providers insist on."""
    for index, message in enumerate(messages):
        if message.role == ASSISTANT and message.toolCalls:
            following = messages[index + 1] if index + 1 < len(messages) else None
            assert following is not None and following.role == TOOL, f"The calls in message {index} have no results."
            assert {done.callId for done in following.toolResults} == {call.id for call in message.toolCalls}
        if message.role == TOOL:
            assert index and messages[index - 1].toolCalls, f"The results in message {index} have no calls."


def script(answers):
    """Answer by what the user last said. A list is used up one entry at a time; an entry that
    can be called runs first, which is how another request gets in while this one is thinking."""
    left = {said: list(given) if isinstance(given, list) else [given] for said, given in answers.items()}

    def answer(request):
        assertWhole([message for message in request.messages if message.role != "state"])
        said = next(message.text for message in reversed(request.messages) if message.role == USER)
        given = left[said].pop(0)
        while callable(given):
            given()
            given = left[said].pop(0)
        return given

    return Ai.fake(answer)


# Two messages -------------------------------------------------------------------------------------

def test_messages_sent_at_once_are_all_kept(store):
    count = 6
    for round in range(5):
        ready = threading.Barrier(count)

        def answer(request):
            ready.wait(20)  # nobody is answered until everybody has loaded the conversation
            return "answer to " + request.messages[-1].text

        Ai.fake(answer)
        name = f"chat{round}"
        assert together(count, lambda number: Support().conversation(name, store).prompt(f"question {number}")) == []
        kept = spoken(store, name)
        assert sorted(kept[0::2]) == [(USER, f"question {number}") for number in range(count)]
        assert kept[1::2] == [(ASSISTANT, "answer to " + text) for _role, text in kept[0::2]]


def test_a_message_sent_while_another_is_answered_is_kept_with_what_was_there_before(store):
    script({"Hello": "Hi.", "First": [lambda: support(store).prompt("Second"), ToolCall("a", "lookUpOrder", {"orderNumber": "1"}), "One."],
            "Second": [ToolCall("b", "lookUpOrder", {"orderNumber": "2"}), "Two."], "Third": "Three."})
    support(store).prompt("Hello")
    response = support(store).prompt("First")
    assert spoken(store) == [(USER, "Hello"), (ASSISTANT, "Hi."), (USER, "Second"), (ASSISTANT, "Two."), (USER, "First"), (ASSISTANT, "One.")]
    assert [message.toDict() for message in response.messages] == [message.toDict() for message in store.load("chat")]
    assert support(store).prompt("Third").text == "Three."


def test_a_conversation_forgotten_while_a_message_is_answered_does_not_come_back(store):
    script({"Hello": "Hi.", "First": [lambda: support(store).forget(), "One."]})
    support(store).prompt("Hello")
    support(store).prompt("First")
    assert spoken(store) == [(USER, "First"), (ASSISTANT, "One.")]


def test_a_store_without_update_still_works():
    store = OldStore()
    script({"Hello": "Hi.", "Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Done."]})
    support(store).prompt("Hello")
    support(store).prompt("Refund 1")
    assert support(store).confirm().text == "Done." and refunded == ["1"]


def test_history_that_is_passed_in_still_replaces_what_was_kept(store):
    script({"Hello": "Hi.", "First": "One."})
    support(store).prompt("Hello")
    support(store).prompt("First", history=[Message.user("Before"), Message.assistant("Yes.")])
    assert spoken(store) == [(USER, "Before"), (ASSISTANT, "Yes."), (USER, "First"), (ASSISTANT, "One.")]


# An action waiting for a yes ----------------------------------------------------------------------

def test_an_action_still_waits_when_another_message_is_answered_after_it(store):
    script({"Slow": [lambda: support(store).prompt("Refund 1"), "Slow answer."],
            "Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."]})
    support(store).prompt("Slow")
    assert [action.tool for action in support(store).pendingActions()] == ["refundOrder"]
    assert support(store).confirm().text == "Refunded." and refunded == ["1"]
    assertWhole(store.load("chat")[:-1] if store.load("chat")[-1].role == "state" else store.load("chat"))
    assert spoken(store) == [(USER, "Slow"), (ASSISTANT, "Slow answer."), (USER, "Refund 1"), (ASSISTANT, "Refunded.")]


def test_of_two_actions_asked_for_at_once_the_last_one_waits(store):
    script({"Refund 1": [lambda: support(store).prompt("Refund 2"), ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded 1."],
            "Refund 2": [ToolCall("b", "refundOrder", {"orderNumber": "2"})]})
    response = support(store).prompt("Refund 1")
    assert [action.arguments for action in support(store).pendingActions()] == [{"orderNumber": "1"}] == [response.pending[0].arguments]
    assert support(store).confirm().text == "Refunded 1." and refunded == ["1"]


def test_an_action_confirmed_twice_at_once_runs_once(store):
    for round in range(5):
        refunded.clear()
        name = f"chat{round}"
        script({"Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."]})
        Support().conversation(name, store).prompt("Refund 1")
        errors = together(5, lambda number: Support().conversation(name, store).confirm())
        assert refunded == ["1"] and len(errors) == 4
        assert all(isinstance(error, ValueError) and "no action waiting" in str(error) for error in errors)
        assert spoken(store, name) == [(USER, "Refund 1"), (ASSISTANT, "Refunded.")]


def test_an_action_is_not_run_again_when_the_model_fails_after_it(store):
    script({"Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), RuntimeError("the model is down")], "Thanks": "You are welcome."})
    support(store).prompt("Refund 1")
    with pytest.raises(RuntimeError):
        support(store).confirm()
    with pytest.raises(ValueError, match="no action waiting"):
        support(store).confirm()
    assert refunded == ["1"]
    assert support(store).prompt("Thanks").text == "You are welcome."
    assert "Order 1 was refunded." in str(store.load("chat"))


def test_a_message_sent_while_an_action_runs_does_not_hide_what_it_did(store):
    script({"Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."], "Hurry": "One moment.", "Next": "Yes?"})
    support(store).prompt("Refund 1")
    during["refund"] = lambda: support(store).prompt("Hurry")
    assert support(store).confirm().text == "Refunded."
    assert refunded == ["1"] and "Order 1 was refunded." in str(store.load("chat"))
    assert spoken(store) == [(USER, "Refund 1"), (ASSISTANT, "Refunded."), (USER, "Hurry"), (ASSISTANT, "One moment.")]
    assert support(store).prompt("Next").text == "Yes?"


def test_a_confirmation_abandoned_before_the_action_ran_can_be_given_again(store):
    script({"Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."]})
    support(store).prompt("Refund 1")
    events = support(store).streamConfirm()
    assert next(events).type == "tool_call"
    events.close()
    assert refunded == [] and support(store).confirm().text == "Refunded." and refunded == ["1"]


def test_an_action_that_was_cut_short_is_reported_as_unknown(store):
    def stop():
        raise KeyboardInterrupt

    fake = script({"Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"})], "Did it work?": "I am not sure."})
    support(store).prompt("Refund 1")
    during["refund"] = stop
    with pytest.raises(KeyboardInterrupt):
        support(store).confirm()
    assert support(store).pendingActions() == []
    support(store).prompt("Did it work?")
    fake.assertToolResult("refundOrder", containing="not known")


def test_a_router_confirms_with_the_agent_that_asked():
    class Chat(Agent):
        description = "Small talk."
        keywords = ["weather"]

    class Orders(Support):
        description = "Orders."
        keywords = ["refund"]

    class Desk(Router):
        agents = [Orders, Chat]

    store = MemoryStore()
    script({"The weather": [lambda: Desk().conversation("chat", store).prompt("refund 1"), "Sunny."],
            "refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."]})
    Desk().conversation("chat", store).prompt("The weather")
    assert Desk().conversation("chat", store).confirm().text == "Refunded." and refunded == ["1"]


# The stores themselves ----------------------------------------------------------------------------

def test_update_never_loses_a_change(store):
    def add(number):
        for turn in range(10):
            store.update("list", lambda messages: [*messages, Message.user(f"{number}.{turn}")])

    assert together(5, add) == []
    assert sorted(message.text for message in store.load("list")) == sorted(f"{number}.{turn}" for number in range(5) for turn in range(10))


def test_update_works_inside_the_applications_own_transaction(database):  # noqa: F811
    store = DatabaseStore()
    with database.transaction():
        store.update("chat", lambda messages: [*messages, Message.user("one")])
        store.update("chat", lambda messages: [*messages, Message.user("two")])
    assert [message.text for message in store.load("chat")] == ["one", "two"]


def test_the_contract_gives_every_store_an_update():
    assert callable(ConversationStore.update)


def test_fields_learned_at_once_are_all_kept(store):
    class Remembering(Support):
        workingMemory = WorkingMemory(schema={"type": "object", "properties": {f"field{number}": {"type": "string"} for number in range(6)}})

    def learn(number):
        agent = Remembering().forUser(7).conversation(f"chat{number}", store)
        Remembering.workingMemory.tool(agent).handle({f"field{number}": str(number)})

    assert together(6, learn) == []
    assert Remembering().forUser(7).conversation("any", store).readWorkingMemory() == {f"field{number}": str(number) for number in range(6)}


def test_recall_finds_both_messages_sent_at_once():
    from venom_ai import MemoryVectorStore, SemanticRecall

    vectors = MemoryVectorStore()

    class Recalling(Support):
        semanticRecall = SemanticRecall(store=vectors)

    store = MemoryStore()
    Ai.fakeEmbeddings()
    script({"Slow": [lambda: Recalling().conversation("chat", store).prompt("Refund 1"), "Slow answer."],
            "Refund 1": [ToolCall("a", "refundOrder", {"orderNumber": "1"}), "Refunded."]})
    Recalling().conversation("chat", store).prompt("Slow")
    Recalling().conversation("chat", store).confirm()
    messages = [message for message in store.load("chat") if message.role != "state"]
    found = vectors.query(SemanticRecall().index, Ai.embed(["anything"])[0], topK=50)
    assert {match.metadata["position"]: match.metadata["text"] for match in found} == {
        position: message.text for position, message in enumerate(messages) if message.role in (USER, ASSISTANT) and message.text}
